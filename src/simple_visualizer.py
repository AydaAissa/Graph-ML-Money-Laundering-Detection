import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt
import numpy as np
import os

class SimpleAMLVisualizer:
    """Visualiseur simple sans dépendances complexes"""
    
    def __init__(self, file_path):
        self.file_path = file_path
        self.df = None
        self.G = None
    
    def load_data(self, sample_size=5000):
        """Charge un échantillon des données"""
        print("📁 Chargement des données...")
        try:
            self.df = pd.read_csv(self.file_path)
            if sample_size and len(self.df) > sample_size:
                self.df = self.df.sample(sample_size, random_state=42)
                print(f"🔧 Échantillon de {sample_size} transactions")
            return True
        except Exception as e:
            print(f"❌ Erreur: {e}")
            return False
    
    def build_graph(self):
        """Construit le graphe"""
        print("🔨 Construction du graphe...")
        self.G = nx.DiGraph()
        
        for _, row in self.df.iterrows():
            source = row['Account']
            target = row['Account.1']
            amount = row['Amount Paid']
            is_laundering = row['Is Laundering']
            
            self.G.add_node(source, type='account')
            self.G.add_node(target, type='account')
            self.G.add_edge(source, target, amount=amount, is_laundering=is_laundering)
        
        print(f"✅ Graphe: {self.G.number_of_nodes()} nœuds, {self.G.number_of_edges()} arêtes")
        return self.G
    
    def create_basic_plot(self):
        """Crée un plot basique"""
        print("🎨 Création de la visualisation...")
        
        # Sous-graphe pour la visualisation
        nodes = list(self.G.nodes())[:100]
        G_viz = self.G.subgraph(nodes).copy()
        
        plt.figure(figsize=(15, 10))
        
        # Layout
        pos = nx.spring_layout(G_viz, k=1, iterations=50)
        
        # Couleurs des nœuds
        node_colors = []
        for node in G_viz.nodes():
            is_suspicious = any(
                G_viz.edges[node, neighbor].get('is_laundering', False) 
                for neighbor in G_viz.neighbors(node)
            )
            node_colors.append('red' if is_suspicious else 'blue')
        
        # Taille des nœuds basée sur le degré
        node_sizes = [300 + 100 * G_viz.degree(node) for node in G_viz.nodes()]
        
        # Dessiner le graphe
        nx.draw_networkx_nodes(G_viz, pos, node_color=node_colors, 
                              node_size=node_sizes, alpha=0.7)
        
        # Arêtes normales (grises)
        normal_edges = [(u, v) for u, v, data in G_viz.edges(data=True) 
                       if not data.get('is_laundering', False)]
        nx.draw_networkx_edges(G_viz, pos, edgelist=normal_edges, 
                              edge_color='gray', width=1, alpha=0.5, 
                              arrows=True, arrowstyle='-|>', arrowsize=10)
        
        # Arêtes suspectes (rouges)
        suspicious_edges = [(u, v) for u, v, data in G_viz.edges(data=True) 
                           if data.get('is_laundering', False)]
        if suspicious_edges:
            nx.draw_networkx_edges(G_viz, pos, edgelist=suspicious_edges, 
                                  edge_color='red', width=3, alpha=0.8,
                                  arrows=True, arrowstyle='-|>', arrowsize=15)
        
        # Labels des nœuds
        labels = {node: str(node)[:6] for node in G_viz.nodes()}
        nx.draw_networkx_labels(G_viz, pos, labels, font_size=8)
        
        # Légende
        from matplotlib.patches import Patch
        legend_elements = [
            Patch(facecolor='blue', label='Compte normal'),
            Patch(facecolor='red', label='Compte suspect'),
            plt.Line2D([0], [0], color='gray', label='Transaction normale'),
            plt.Line2D([0], [0], color='red', label='Transaction suspecte')
        ]
        plt.legend(handles=legend_elements, loc='upper right')
        
        plt.title(f"Réseau AML - {G_viz.number_of_nodes()} nœuds, {G_viz.number_of_edges()} transactions")
        plt.axis('off')
        plt.tight_layout()
        
        # Sauvegarder
        plt.savefig('aml_network_simple.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        print("✅ Visualisation sauvegardée: aml_network_simple.png")
    
    def create_statistics(self):
        """Crée des statistiques et graphiques simples"""
        print("📊 Génération des statistiques...")
        
        # Statistiques de base
        stats = {
            'Nœuds totaux': self.G.number_of_nodes(),
            'Transactions totales': self.G.number_of_edges(),
            'Transactions suspectes': sum(1 for _, _, d in self.G.edges(data=True) if d.get('is_laundering', False))
        }
        
        # Graphique des montants
        amounts = [d['amount'] for _, _, d in self.G.edges(data=True)]
        laundering_amounts = [d['amount'] for _, _, d in self.G.edges(data=True) if d.get('is_laundering', False)]
        
        plt.figure(figsize=(12, 4))
        
        # Histogramme des montants
        plt.subplot(1, 2, 1)
        plt.hist(amounts, bins=50, alpha=0.7, color='blue')
        plt.title('Distribution des montants')
        plt.xlabel('Montant')
        plt.ylabel('Fréquence')
        
        # Pie chart des transactions suspectes
        plt.subplot(1, 2, 2)
        labels = ['Normales', 'Suspectes']
        sizes = [stats['Transactions totales'] - stats['Transactions suspectes'], 
                stats['Transactions suspectes']]
        colors = ['lightblue', 'red']
        plt.pie(sizes, labels=labels, colors=colors, autopct='%1.1f%%', startangle=90)
        plt.title('Transactions suspectes vs normales')
        
        plt.tight_layout()
        plt.savefig('aml_statistics.png', dpi=300, bbox_inches='tight')
        plt.show()
        
        # Afficher les statistiques
        print("\n📈 STATISTIQUES:")
        for key, value in stats.items():
            print(f"   {key}: {value}")
        
        if amounts:
            print(f"   Montant moyen: ${np.mean(amounts):,.2f}")
            print(f"   Montant max: ${np.max(amounts):,.2f}")
        
        print("✅ Statistiques sauvegardées: aml_statistics.png")
    
    def export_data(self):
        """Exporte les données en CSV"""
        print("💾 Exportation des données...")
        
        # Nœuds
        nodes_data = []
        for node in self.G.nodes():
            nodes_data.append({
                'node_id': node,
                'degree': self.G.degree(node)
            })
        pd.DataFrame(nodes_data).to_csv('aml_nodes.csv', index=False)
        
        # Arêtes
        edges_data = []
        for u, v, data in self.G.edges(data=True):
            edges_data.append({
                'source': u,
                'target': v,
                'amount': data['amount'],
                'is_laundering': data['is_laundering']
            })
        pd.DataFrame(edges_data).to_csv('aml_edges.csv', index=False)
        
        print("✅ Données exportées: aml_nodes.csv, aml_edges.csv")

def main():
    """Fonction principale"""
    print("="*50)
    print("🌐 VISUALISATEUR AML SIMPLIFIÉ")
    print("="*50)
    
    # Chemin du fichier
    FILE_PATH = "C:/Users/MSI/Desktop/aml_Detection_project/new_GNN - Copie/data/HI-Small_Trans.csv"
    
    # Vérifier que le fichier existe
    if not os.path.exists(FILE_PATH):
        print(f"❌ Fichier non trouvé: {FILE_PATH}")
        print("💡 Assurez-vous d'être dans le bon dossier")
        return
    
    # Initialiser le visualiseur
    viz = SimpleAMLVisualizer(FILE_PATH)
    
    # Charger les données
    if not viz.load_data(sample_size=5000):
        return
    
    # Construire le graphe
    viz.build_graph()
    
    # Créer les visualisations
    viz.create_basic_plot()
    viz.create_statistics()
    viz.export_data()
    
    print("\n🎉 TERMINÉ!")
    print("📁 Fichiers générés:")
    print("   - aml_network_simple.png (Visualisation du graphe)")
    print("   - aml_statistics.png (Statistiques)")
    print("   - aml_nodes.csv (Liste des comptes)")
    print("   - aml_edges.csv (Liste des transactions)")

if __name__ == "__main__":
    main()