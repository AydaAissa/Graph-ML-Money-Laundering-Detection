import pandas as pd
import numpy as np
import networkx as nx
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score

class ClassicalFeatureExtractor:
    """Extrait les features classiques pour Random Forest"""
    
    def __init__(self, G):
        self.G = G
        
    def extract_node_features(self):
        """Features des nœuds (comptes)"""
        print("\n🔍 Extraction des features des nœuds...")
        
        features = pd.DataFrame()
        features['node'] = list(self.G.nodes())
        
        # Degrés
        in_deg = dict(self.G.in_degree())
        out_deg = dict(self.G.out_degree())
        features['in_degree'] = features['node'].map(in_deg)
        features['out_degree'] = features['node'].map(out_deg)
        features['total_degree'] = features['in_degree'] + features['out_degree']
        
        # Centralités
        print("  - Calcul des centralités...")
        features['betweenness'] = features['node'].map(nx.betweenness_centrality(self.G))
        features['pagerank'] = features['node'].map(nx.pagerank(self.G))
        
        # Clustering (graphe non-dirigé)
        G_undirected = self.G.to_undirected()
        features['clustering'] = features['node'].map(nx.clustering(G_undirected))
        
        # Statistiques des transactions
        print("  - Calcul des statistiques des transactions...")
        total_in = {}
        total_out = {}
        for node in self.G.nodes():
            total_in[node] = sum([self.G[u][node]['amount'] for u in self.G.predecessors(node)])
            total_out[node] = sum([self.G[node][v]['amount'] for v in self.G.successors(node)])
        
        features['total_amount_in'] = features['node'].map(total_in)
        features['total_amount_out'] = features['node'].map(total_out)
        features['balance'] = features['total_amount_in'] - features['total_amount_out']
        
        # Ratios
        features['in_out_ratio'] = features['in_degree'] / (features['out_degree'] + 1e-10)
        features['amount_in_out_ratio'] = features['total_amount_in'] / (features['total_amount_out'] + 1e-10)
        
        print(f"✅ {len(features)} nœuds avec {len(features.columns)-1} features")
        return features
    
    def extract_edge_features(self, node_features):
        """Features des edges (transactions)"""
        print("\n🔍 Extraction des features des edges...")
        
        edges_features = []
        
        for u, v, data in self.G.edges(data=True):
            u_feat = node_features[node_features['node'] == u].iloc[0]
            v_feat = node_features[node_features['node'] == v].iloc[0]
            
            feature = {
                'source': u, 'target': v, 'amount': data['amount'], 'is_laundering': data['is_laundering'],
                'src_in_degree': u_feat['in_degree'], 'src_out_degree': u_feat['out_degree'],
                'src_betweenness': u_feat['betweenness'], 'src_pagerank': u_feat['pagerank'],
                'tgt_in_degree': v_feat['in_degree'], 'tgt_out_degree': v_feat['out_degree'],
                'tgt_betweenness': v_feat['betweenness'], 'tgt_pagerank': v_feat['pagerank'],
                'degree_diff': abs(u_feat['total_degree'] - v_feat['total_degree']),
                'in_degree_product': u_feat['in_degree'] * v_feat['in_degree'],
                'out_degree_product': u_feat['out_degree'] * v_feat['out_degree'],
            }
            
            # Common neighbors (Jaccard)
            neighbors_u = set(self.G.neighbors(u))
            neighbors_v = set(self.G.neighbors(v))
            feature['jaccard_similarity'] = len(neighbors_u & neighbors_v) / len(neighbors_u | neighbors_v) if len(neighbors_u | neighbors_v) > 0 else 0
            
            edges_features.append(feature)
        
        df_edges = pd.DataFrame(edges_features)
        print(f"✅ {len(df_edges)} edges avec {len(df_edges.columns)-3} features")
        return df_edges

class RandomForestClassifier_AML:
    """Classifieur Random Forest pour AML"""
    
    def __init__(self, n_estimators=100, random_state=42):
        self.model = RandomForestClassifier(
            n_estimators=n_estimators, max_depth=20, min_samples_split=10,
            min_samples_leaf=5, class_weight='balanced', random_state=random_state, n_jobs=-1
        )
        self.feature_cols = None
        
    def train(self, X, y):
        """Entraîne le modèle"""
        print("\n🌲 Entraînement Random Forest...")
        
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        self.feature_cols = X.columns.tolist()
        self.model.fit(X_train, y_train)
        
        y_pred = self.model.predict(X_test)
        y_proba = self.model.predict_proba(X_test)[:, 1]
        
        print("\n📊 Résultats Random Forest:")
        print(classification_report(y_test, y_pred))
        print(f"ROC-AUC: {roc_auc_score(y_test, y_proba):.4f}")
        
        feature_importance = pd.DataFrame({
            'feature': self.feature_cols, 'importance': self.model.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print("\n🔝 Top 10 features les plus importantes:")
        print(feature_importance.head(10))
        
        return self.model, X_test, y_test, y_pred