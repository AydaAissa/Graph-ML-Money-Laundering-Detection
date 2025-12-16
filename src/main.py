import sys
import os
import pickle
import warnings
warnings.filterwarnings('ignore')

# 🔥 CONFIGURATION DEBUG
DEBUG = True  # True for fast testing, False for full dataset

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from data_loader import AMLDataLoader
from classical_methods import ClassicalFeatureExtractor, RandomForestClassifier_AML
from shallow_embeddings import Node2VecEmbedder, DeepWalkEmbedder, combine_features_with_embeddings
from gnn_models_edge import GIN_EdgeClassifier, GAT_EdgeClassifier
from gnn_trainer_edge import EdgeGNNTrainer
import torch
from torch_geometric.data import Data

class PyGDataConverter:
    """Convert graph data to PyTorch Geometric format for edge classification"""
    
    def __init__(self, G, node_features):
        self.G = G
        self.node_features = node_features
        
    def convert_to_pyg(self):
        print("\n🔄 Conversion vers PyTorch Geometric...")
        
        # Create node mapping
        node_to_idx = {node: idx for idx, node in enumerate(self.G.nodes())}
        
        # Node features
        node_feat_cols = [col for col in self.node_features.columns if col != 'node']
        X = torch.tensor(self.node_features[node_feat_cols].values, dtype=torch.float)
        
        # Build edge list and extract all edges (we'll split them later)
        all_edges = []
        edge_attrs = []
        edge_labels = []
        
        for u, v, data in self.G.edges(data=True):
            all_edges.append([node_to_idx[u], node_to_idx[v]])
            edge_attrs.append(data['amount'])
            edge_labels.append(data['is_laundering'])
        
        # Convert to PyG format
        # edge_index: full graph structure for message passing
        edge_index = torch.tensor(all_edges, dtype=torch.long).t().contiguous()
        edge_attr = torch.tensor(edge_attrs, dtype=torch.float).unsqueeze(1)
        y = torch.tensor(edge_labels, dtype=torch.long)
        
        data = Data(x=X, edge_index=edge_index, edge_attr=edge_attr, y=y)
        
        print(f"✅ PyG Data created:")
        print(f"   - Nodes: {data.num_nodes}")
        print(f"   - Edges: {data.num_edges}")
        print(f"   - Node features: {data.num_node_features}")
        print(f"   - Edge feature dim: {edge_attr.shape[1]}")
        
        return data

def run_complete_pipeline(file_path, debug=False):
    """Execute the complete AML detection pipeline"""
    
    print("="*60)
    print("🚀 DÉMARRAGE DU PIPELINE COMPLET AML")
    if debug:
        print("🔧 MODE DEBUG ACTIVÉ - Sous-échantillonnage")
    print("="*60)
    
    # ========== 1. DATA LOADING ==========
    loader = AMLDataLoader(file_path)
    df = loader.load_data()
    
    if df is None:
        print("❌ Data loading failed")
        return None
    
    G = loader.build_graph()
    
    if G is None:
        print("❌ Graph construction failed")
        return None
    
    # DEBUG: Subsample graph
    if debug:
        print("\n🔧 MODE DEBUG: Subsampling graph...")
        nodes = list(G.nodes())[:1000]
        G = G.subgraph(nodes).copy()
        print(f"🔧 Reduced graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    
    # ========== 2. CLASSICAL METHODS ==========
    print("\n" + "="*60)
    print("📊 PARTIE 1: CLASSICAL ML")
    print("="*60)
    
    extractor = ClassicalFeatureExtractor(G)
    node_features = extractor.extract_node_features()
    edge_features = extractor.extract_edge_features(node_features)
    
    # Prepare features for Random Forest
    feature_columns = [col for col in edge_features.columns 
                      if col not in ['source', 'target', 'is_laundering']]
    
    if not feature_columns:
        print("❌ No features found")
        return None
    
    X_classical = edge_features[feature_columns]
    y = edge_features['is_laundering']
    
    print(f"📊 Features for RF: {X_classical.shape}")
    print(f"📊 Label distribution: {y.value_counts().to_dict()}")
    
    # Check if we have both classes
    if len(y.unique()) < 2:
        print("❌ Imbalanced data: only one class present")
        return None
    
    rf_classifier = RandomForestClassifier_AML()
    rf_model, X_test, y_test, y_pred = rf_classifier.train(X_classical, y)
    
    # ========== 3. SHALLOW EMBEDDINGS ==========
    print("\n" + "="*60)
    print("🧠 PARTIE 2: SHALLOW EMBEDDINGS")
    print("="*60)
    
    # Node2Vec
    if G.number_of_nodes() > 100000:
        print("📉 Large graph, skipping Node2Vec...")
        n2v_embeddings = None
    else:
        n2v = Node2VecEmbedder(dimensions=64)
        n2v_embeddings = n2v.fit(G)
    
    if n2v_embeddings:
        combined_features = combine_features_with_embeddings(edge_features, n2v_embeddings)
        combined_feature_cols = [col for col in combined_features.columns 
                               if col not in ['source', 'target', 'is_laundering']]
        X_combined = combined_features[combined_feature_cols]
        
        rf_combined = RandomForestClassifier_AML(n_estimators=150)
        print("\n📈 Training with classical + embeddings...")
        rf_combined.train(X_combined, y)
    else:
        print("⚠️ Node2Vec skipped")
    
    # DeepWalk
    dw = DeepWalkEmbedder(dimensions=64)
    dw_embeddings = dw.fit(G)
    
    # ========== 4. GNN PREPARATION ==========
    print("\n" + "="*60)
    print("🔬 PARTIE 3: GNN PREPARATION")
    print("="*60)
    
    converter = PyGDataConverter(G, node_features)
    pyg_data = converter.convert_to_pyg()
    
    print("\n✅ Data ready for GNN!")
    
    return {
        'graph': G,
        'node_features': node_features,
        'edge_features': edge_features,
        'rf_model': rf_model,
        'n2v_embeddings': n2v_embeddings,
        'dw_embeddings': dw_embeddings,
        'pyg_data': pyg_data
    }

def run_gnn_experiments(pyg_data, device='cuda' if torch.cuda.is_available() else 'cpu'):
    """Run GNN experiments for edge classification"""
    
    if pyg_data is None:
        print("❌ PyG data not available")
        return
    
    print("\n" + "="*80)
    print("🧪 GNN EDGE CLASSIFICATION EXPERIMENTS")
    print("="*80)
    print(f"Device: {device}")
    
    # Create output directories
    os.makedirs('../models', exist_ok=True)
    os.makedirs('../results', exist_ok=True)
    
    # Split edges for train/val/test
    num_edges = pyg_data.y.size(0)
    indices = torch.randperm(num_edges)
    
    train_size = int(0.7 * num_edges)
    val_size = int(0.15 * num_edges)
    
    train_idx = indices[:train_size]
    val_idx = indices[train_size:train_size+val_size]
    test_idx = indices[train_size+val_size:]
    
    print(f"\n📊 Data split:")
    print(f"   Train: {len(train_idx)} edges")
    print(f"   Val: {len(val_idx)} edges")
    print(f"   Test: {len(test_idx)} edges")
    
    # Prepare edge indices and labels for each split
    # For edge classification, edge_label_index contains the edges we want to classify
    train_edge_idx = pyg_data.edge_index[:, train_idx]
    train_labels = pyg_data.y[train_idx]
    train_edge_attr = pyg_data.edge_attr[train_idx] if pyg_data.edge_attr is not None else None
    
    val_edge_idx = pyg_data.edge_index[:, val_idx]
    val_labels = pyg_data.y[val_idx]
    val_edge_attr = pyg_data.edge_attr[val_idx] if pyg_data.edge_attr is not None else None
    
    test_edge_idx = pyg_data.edge_index[:, test_idx]
    test_labels = pyg_data.y[test_idx]
    test_edge_attr = pyg_data.edge_attr[test_idx] if pyg_data.edge_attr is not None else None
    
    results = {}
    
    # ========== GIN ==========
    print("\n" + "-"*80)
    print("1️⃣  GIN (Graph Isomorphism Network) - Edge Classification")
    print("-"*80)
    
    try:
        gin_model = GIN_EdgeClassifier(
            num_features=pyg_data.num_node_features,
            num_gnn_layers=3,
            n_hidden=64,
            edge_dim=1 if pyg_data.edge_attr is not None else 0
        )
        
        gin_trainer = EdgeGNNTrainer(gin_model, device)
        gin_trainer.train(
            pyg_data, train_edge_idx, train_labels, train_edge_attr,
            pyg_data, val_edge_idx, val_labels, val_edge_attr,
            epochs=50, lr=0.001
        )
        
        test_loss, test_acc, test_pred, test_proba = gin_trainer.test(
            pyg_data, test_edge_idx, test_labels, test_edge_attr
        )
        
        gin_trainer.plot_training_curves()
        
        results['GIN'] = {
            'accuracy': test_acc,
            'loss': test_loss
        }
        
        print(f"✅ GIN completed: Acc={test_acc:.4f}")
        
    except Exception as e:
        print(f"❌ GIN error: {e}")
        import traceback
        traceback.print_exc()
    
    # ========== GAT ==========
    print("\n" + "-"*80)
    print("2️⃣  GAT (Graph Attention Network) - Edge Classification")
    print("-"*80)
    
    try:
        gat_model = GAT_EdgeClassifier(
            num_features=pyg_data.num_node_features,
            num_gnn_layers=3,
            n_hidden=64,
            n_heads=4,
            edge_dim=1 if pyg_data.edge_attr is not None else 0
        )
        
        gat_trainer = EdgeGNNTrainer(gat_model, device)
        gat_trainer.train(
            pyg_data, train_edge_idx, train_labels, train_edge_attr,
            pyg_data, val_edge_idx, val_labels, val_edge_attr,
            epochs=50, lr=0.001
        )
        
        test_loss, test_acc, test_pred, test_proba = gat_trainer.test(
            pyg_data, test_edge_idx, test_labels, test_edge_attr
        )
        
        results['GAT'] = {
            'accuracy': test_acc,
            'loss': test_loss
        }
        
        print(f"✅ GAT completed: Acc={test_acc:.4f}")
        
    except Exception as e:
        print(f"❌ GAT error: {e}")
        import traceback
        traceback.print_exc()
    
    # Print summary
    print("\n" + "="*80)
    print("📊 RESULTS SUMMARY")
    print("="*80)
    if results:
        for model_name, metrics in results.items():
            print(f"{model_name}:")
            for metric_name, value in metrics.items():
                print(f"  {metric_name}: {value:.4f}")
    else:
        print("No results available")
    
    print("\n✅ GNN EXPERIMENTS COMPLETED!")
    print("="*80)
    
    return results

if __name__ == "__main__":
    # File path
    FILE_PATH = "C:/Users/MSI/Desktop/aml_Detection_project/new_GNN - Copie/data/HI-Small_Trans.csv"
    
    # Run complete pipeline
    results = run_complete_pipeline(FILE_PATH, debug=DEBUG)
    
    if results is not None:
        # Save results
        print("\n💾 Saving results...")
        os.makedirs('../results', exist_ok=True)
        with open('../results/aml_pipeline_results.pkl', 'wb') as f:
            pickle.dump(results, f)
        print("✅ Results saved to ../results/aml_pipeline_results.pkl")
        
          # 🔥 MODIFICATION : TOUJOURS lancer les GNN
        pyg_data = results['pyg_data']
        print(f"\n🎯 Lancement des GNN sur le graphe COMPLET:")
        print(f"   - {pyg_data.num_nodes} nœuds")
        print(f"   - {pyg_data.num_edges} arêtes")
        print(f"   - {pyg_data.num_node_features} features par nœud")
        
        run_gnn_experiments(pyg_data, device='cuda' if torch.cuda.is_available() else 'cpu')
    else:
        print("❌ Le pipeline a échoué. Vérifiez vos données.")