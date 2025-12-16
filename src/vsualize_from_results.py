import pickle
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
from collections import Counter
import os

class ResultsVisualizer:
    """Visualise les résultats du pipeline AML à partir du fichier pickle"""
    
    def __init__(self, results_path="results/aml_pipeline_results.pkl"):
        self.results_path = results_path
        self.results = None
        self.G = None
        self.load_results()
    
    def load_results(self):
        """Charge les résultats sauvegardés"""
        print("📁 Chargement des résultats...")
        try:
            with open(self.results_path, 'rb') as f:
                self.results = pickle.load(f)
            
            self.G = self.results['graph']
            print(f"✅ Résultats chargés:")
            print(f"   - Graphe: {self.G.number_of_nodes()} nœuds, {self.G.number_of_edges()} arêtes")
            
            if 'node_features' in self.results:
                print(f"   - Features nœuds: {self.results['node_features'].shape}")
            if 'edge_features' in self.results:
                print(f"   - Features arêtes: {self.results['edge_features'].shape}")
            if 'rf_model' in self.results:
                print(f"   - Modèle Random Forest: ✓")
            if 'n2v_embeddings' in self.results:
                print(f"   - Embeddings Node2Vec: {len(self.results['n2v_embeddings'])} nœuds")
            if 'dw_embeddings' in self.results:
                print(f"   - Embeddings DeepWalk: {len(self.results['dw_embeddings'])} nœuds")
                
            return True
        except Exception as e:
            print(f"❌ Erreur: {e}")
            return False
    
    def create_comprehensive_visualization(self):
        """Crée une visualisation complète du graphe"""
        print("\n🎨 Création de la visualisation complète...")
        
        # Sous-échantillonnage pour la visualisation
        nodes = list(self.G.nodes())[:200]
        G_viz = self.G.subgraph(nodes).copy()
        
        plt.figure(figsize=(16, 12))
        
        # Layout
        pos = nx.spring_layout(G_viz, k=1, iterations=50, seed=42)
        
        # 1. Préparer les données des nœuds
        node_colors = []
        node_sizes = []
        node_labels = {}
        
        for i, node in enumerate(G_viz.nodes()):
            # Couleur basée sur l'implication dans le blanchiment
            is_suspicious = any(
                G_viz.edges[node, neighbor].get('is_laundering', False) 
                for neighbor in G_viz.neighbors(node)
            )
            node_colors.append('red' if is_suspicious else 'blue')
            
            # Taille basée sur le degré
            degree = G_viz.degree(node)
            node_sizes.append(300 + degree * 20)
            
            # Labels pour les nœuds importants
            if degree > 5 or is_suspicious:
                node_labels[node] = str(node)[:8]
        
        # 2. Dessiner les nœuds
        nx.draw_networkx_nodes(G_viz, pos, 
                              node_color=node_colors,
                              node_size=node_sizes,
                              alpha=0.8,
                              edgecolors='black',
                              linewidths=1)
        
        # 3. Dessiner les arêtes
        # Arêtes normales
        normal_edges = [(u, v) for u, v, data in G_viz.edges(data=True) 
                       if not data.get('is_laundering', False)]
        nx.draw_networkx_edges(G_viz, pos, 
                              edgelist=normal_edges,
                              edge_color='gray',
                              width=1,
                              alpha=0.6,
                              arrows=True,
                              arrowstyle='-|>',
                              arrowsize=15)
        
        # Arêtes suspectes
        suspicious_edges = [(u, v) for u, v, data in G_viz.edges(data=True) 
                           if data.get('is_laundering', False)]
        if suspicious_edges:
            nx.draw_networkx_edges(G_viz, pos,
                                  edgelist=suspicious_edges,
                                  edge_color='red',
                                  width=3,
                                  alpha=0.8,
                                  arrows=True,
                                  arrowstyle='-|>',
                                  arrowsize=20)
        
        # 4. Labels
        nx.draw_networkx_labels(G_viz, pos, node_labels, font_size=8)
        
        # 5. Légende
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor='blue', label='Compte normal', alpha=0.8),
            Patch(facecolor='red', label='Compte suspect', alpha=0.8),
            plt.Line2D([0], [0], color='gray', lw=2, label='Transaction normale'),
            plt.Line2D([0], [0], color='red', lw=3, label='Transaction suspecte')
        ]
        plt.legend(handles=legend_elements, loc='upper right', fontsize=10)
        
        plt.title(f'Réseau AML - Visualisation des Résultats\n'
                 f'{G_viz.number_of_nodes()} nœuds, {G_viz.number_of_edges()} transactions',
                 fontsize=14, pad=20)
        plt.axis('off')
        
        plt.tight_layout()
        plt.savefig('results_network.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("✅ Visualisation sauvegardée: results_network.png")
    
    def analyze_laundering_patterns(self):
        """Analyse approfondie des patterns de blanchiment"""
        print("\n🔍 Analyse des patterns de blanchiment...")
        
        # Statistiques détaillées
        laundering_edges = [(u, v, data) for u, v, data in self.G.edges(data=True) 
                           if data.get('is_laundering', False)]
        
        if not laundering_edges:
            print("❌ Aucune transaction suspecte trouvée")
            return
        
        # Montants des transactions suspectes
        amounts = [data['amount'] for _, _, data in laundering_edges]
        
        plt.figure(figsize=(15, 10))
        
        # 1. Distribution des montants suspects
        plt.subplot(2, 3, 1)
        plt.hist(amounts, bins=30, color='red', alpha=0.7, edgecolor='black')
        plt.title('Distribution des montants suspects')
        plt.xlabel('Montant')
        plt.ylabel('Fréquence')
        plt.grid(True, alpha=0.3)
        
        # 2. Top comptes suspects
        plt.subplot(2, 3, 2)
        account_activity = {}
        for u, v, data in laundering_edges:
            account_activity[u] = account_activity.get(u, 0) + 1
            account_activity[v] = account_activity.get(v, 0) + 1
        
        top_accounts = dict(sorted(account_activity.items(), 
                                 key=lambda x: x[1], reverse=True)[:10])
        
        if top_accounts:
            plt.bar(range(len(top_accounts)), list(top_accounts.values()), 
                   color='coral', alpha=0.7)
            plt.title('Top 10 comptes suspects')
            plt.xlabel('Comptes')
            plt.ylabel('Transactions suspectes')
            plt.xticks(range(len(top_accounts)), 
                      [str(k)[:6] for k in top_accounts.keys()], 
                      rotation=45)
        
        # 3. Comparaison montants suspects vs normaux
        plt.subplot(2, 3, 3)
        normal_amounts = [data['amount'] for _, _, data in self.G.edges(data=True) 
                         if not data.get('is_laundering', False)]
        
        if normal_amounts and amounts:
            plt.boxplot([normal_amounts[:1000], amounts], 
                       labels=['Normales', 'Suspectes'])
            plt.title('Comparaison des montants')
            plt.ylabel('Montant')
        
        # 4. Pattern temporel (si disponible)
        plt.subplot(2, 3, 4)
        # Compter les transactions par type
        labels = ['Normales', 'Suspectes']
        sizes = [len(normal_amounts), len(amounts)]
        colors = ['lightblue', 'red']
        plt.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', 
               startangle=90, explode=(0, 0.1))
        plt.title('Répartition transactions')
        
        # 5. Distribution des degrés des comptes suspects
        plt.subplot(2, 3, 5)
        suspicious_nodes = set()
        for u, v, _ in laundering_edges:
            suspicious_nodes.add(u)
            suspicious_nodes.add(v)
        
        suspicious_degrees = [self.G.degree(node) for node in suspicious_nodes]
        if suspicious_degrees:
            plt.hist(suspicious_degrees, bins=20, color='orange', alpha=0.7)
            plt.title('Degrés des comptes suspects')
            plt.xlabel('Degré')
            plt.ylabel('Nombre de comptes')
        
        # 6. Montants cumulés
        plt.subplot(2, 3, 6)
        cumulative_laundering = np.cumsum(sorted(amounts, reverse=True))
        plt.plot(cumulative_laundering, color='red', linewidth=2)
        plt.title('Montants suspects cumulés')
        plt.xlabel('Transactions')
        plt.ylabel('Montant cumulé')
        plt.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('laundering_analysis.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("✅ Analyse sauvegardée: laundering_analysis.png")
    
    def visualize_feature_importance(self):
        """Visualise l'importance des features du Random Forest"""
        if 'rf_model' not in self.results:
            print("❌ Modèle Random Forest non trouvé")
            return
        
        print("\n📊 Visualisation de l'importance des features...")
        
        rf_model = self.results['rf_model']
        
        # Vérifier si le modèle a feature_importances_
        if hasattr(rf_model, 'feature_importances_'):
            # Récupérer les noms des features
            if 'edge_features' in self.results:
                feature_columns = [col for col in self.results['edge_features'].columns 
                                 if col not in ['source', 'target', 'is_laundering']]
                
                # Trier par importance
                feature_imp = pd.DataFrame({
                    'feature': feature_columns,
                    'importance': rf_model.feature_importances_
                }).sort_values('importance', ascending=False)
                
                # Visualiser les top features
                plt.figure(figsize=(10, 8))
                plt.barh(feature_imp['feature'][:15], feature_imp['importance'][:15])
                plt.xlabel('Importance')
                plt.title('Top 15 Features les plus importantes (Random Forest)')
                plt.gca().invert_yaxis()
                plt.tight_layout()
                plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
                plt.show()
                
                print("✅ Importance des features sauvegardée: feature_importance.png")
                
                # Afficher le top 10
                print("\n🔝 Top 10 features:")
                for i, row in feature_imp.head(10).iterrows():
                    print(f"   {row['feature']}: {row['importance']:.4f}")
    
    def create_model_comparison(self):
        """Crée une comparaison des modèles (si disponible)"""
        print("\n⚖️ Comparaison des approches...")
        
        # Cette fonction peut être étendue si vous avez sauvegardé les métriques des modèles
        models_data = []
        
        # Random Forest
        if 'rf_model' in self.results:
            models_data.append(('Random Forest', 'Classique'))
        
        # Embeddings
        if 'n2v_embeddings' in self.results:
            models_data.append(('Node2Vec', 'Embedding'))
        if 'dw_embeddings' in self.results:
            models_data.append(('DeepWalk', 'Embedding'))
        
        # GNN (vous devriez sauvegarder ces résultats aussi)
        models_data.append(('GIN', 'GNN'))
        models_data.append(('GAT', 'GNN'))
        
        # Créer un tableau récapitulatif
        plt.figure(figsize=(12, 6))
        
        categories = ['Classique', 'Embedding', 'GNN']
        counts = [len([m for m in models_data if m[1] == cat]) for cat in categories]
        
        plt.bar(categories, counts, color=['skyblue', 'lightgreen', 'lightcoral'])
        plt.title('Répartition des modèles implémentés')
        plt.ylabel('Nombre de modèles')
        
        for i, count in enumerate(counts):
            plt.text(i, count + 0.1, str(count), ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig('model_comparison.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("✅ Comparaison des modèles sauvegardée: model_comparison.png")
    
    def export_detailed_report(self):
        """Exporte un rapport détaillé en CSV"""
        print("\n📄 Exportation du rapport détaillé...")
        
        # 1. Rapport des comptes
        accounts_data = []
        for node in self.G.nodes():
            degree = self.G.degree(node)
            is_suspicious = any(
                self.G.edges[node, neighbor].get('is_laundering', False) 
                for neighbor in self.G.neighbors(node)
            )
            
            accounts_data.append({
                'account_id': node,
                'degree': degree,
                'is_suspicious': is_suspicious,
                'suspicious_transactions': sum(
                    1 for neighbor in self.G.neighbors(node) 
                    if self.G.edges[node, neighbor].get('is_laundering', False)
                )
            })
        
        accounts_df = pd.DataFrame(accounts_data)
        accounts_df.to_csv('detailed_accounts_report.csv', index=False)
        
        # 2. Rapport des transactions suspectes
        suspicious_transactions = []
        for u, v, data in self.G.edges(data=True):
            if data.get('is_laundering', False):
                suspicious_transactions.append({
                    'source_account': u,
                    'target_account': v,
                    'amount': data['amount'],
                    'timestamp': data.get('timestamp', 'N/A')
                })
        
        if suspicious_transactions:
            pd.DataFrame(suspicious_transactions).to_csv('suspicious_transactions.csv', index=False)
        
        # 3. Statistiques globales
        stats = {
            'total_nodes': self.G.number_of_nodes(),
            'total_edges': self.G.number_of_edges(),
            'suspicious_edges': sum(1 for _, _, d in self.G.edges(data=True) if d.get('is_laundering', False)),
            'suspicious_nodes': len(set(
                node for u, v, d in self.G.edges(data=True) 
                if d.get('is_laundering', False) 
                for node in [u, v]
            )),
            'suspicious_ratio': f"{sum(1 for _, _, d in self.G.edges(data=True) if d.get('is_laundering', False)) / self.G.number_of_edges() * 100:.2f}%"
        }
        
        stats_df = pd.DataFrame([stats])
        stats_df.to_csv('global_statistics.csv', index=False)
        
        print("✅ Rapports exportés:")
        print("   - detailed_accounts_report.csv")
        print("   - suspicious_transactions.csv")
        print("   - global_statistics.csv")

def main():
    """Fonction principale"""
    print("="*60)
    print("📊 VISUALISATION DES RÉSULTATS AML")
    print("="*60)
    
    # Initialiser le visualiseur
    viz = ResultsVisualizer("C:/Users/MSI/Desktop/aml_Detection_project/new_GNN - Copie/results/aml_pipeline_results.pkl")
    
    if viz.results is None:
        print("❌ Impossible de charger les résultats")
        return
    
    # Créer toutes les visualisations
    viz.create_comprehensive_visualization()
    viz.analyze_laundering_patterns()
    viz.visualize_feature_importance()
    viz.create_model_comparison()
    viz.export_detailed_report()
    
    print("\n🎉 TOUTES LES VISUALISATIONS SONT TERMINÉES!")
    print("📁 Fichiers générés:")
    print("   - results_network.png (Graphe complet)")
    print("   - laundering_analysis.png (Analyse détaillée)")
    print("   - feature_importance.png (Importance des features)")
    print("   - model_comparison.png (Comparaison modèles)")
    print("   - detailed_accounts_report.csv (Rapport comptes)")
    print("   - suspicious_transactions.csv (Transactions suspectes)")
    print("   - global_statistics.csv (Statistiques globales)")

if __name__ == "__main__":
    main()