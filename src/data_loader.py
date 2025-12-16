import pandas as pd
import numpy as np
import networkx as nx

class AMLDataLoader:
    """Charge et prépare les données IBM AML"""
    
    def __init__(self, file_path):
        self.file_path = file_path
        self.df = None
        self.G = None
        
    def load_data(self):
        """Charge le fichier CSV des transactions"""
        print("📁 Chargement des données...")
        self.df = pd.read_csv(self.file_path)
        print(f"✅ {len(self.df)} transactions chargées")
        print(f"📊 Colonnes: {list(self.df.columns)}")
        
        # Afficher un aperçu des données pour debug
        print("\n🔍 Aperçu des premières lignes:")
        print(self.df.head(3))
        
        return self.df
    
    def build_graph(self):
        """Construit le graphe dirigé des transactions en utilisant les colonnes réelles"""
        print("\n🔨 Construction du graphe...")
        self.G = nx.DiGraph()
        
        # Vérifier quelles colonnes existent
        print("🔍 Recherche des colonnes pertinentes...")
        
        # Déterminer les colonnes source et target
        # Dans vos données, 'Account' est la source et 'Account.1' est la target
        source_col = 'Account'
        target_col = 'Account.1'
        amount_col = 'Amount Paid'
        label_col = 'Is Laundering'
        timestamp_col = 'Timestamp'
        
        print(f"   Source: {source_col}")
        print(f"   Target: {target_col}")
        print(f"   Amount: {amount_col}")
        print(f"   Label: {label_col}")
        
        nodes_added = set()
        edges_added = 0
        
        for _, row in self.df.iterrows():
            source_node = row[source_col]
            target_node = row[target_col]
            
            # Ajouter les nœuds s'ils n'existent pas déjà
            if source_node not in nodes_added:
                self.G.add_node(source_node, type='account')
                nodes_added.add(source_node)
            
            if target_node not in nodes_added:
                self.G.add_node(target_node, type='account')
                nodes_added.add(target_node)
            
            # Ajouter l'edge avec ses attributs
            edge_attrs = {
                'amount': row[amount_col],
                'is_laundering': row[label_col],
                'timestamp': row[timestamp_col]
            }
            
            # Ajouter les colonnes optionnelles si elles existent
            if 'From Bank' in self.df.columns:
                edge_attrs['from_bank'] = row['From Bank']
            if 'To Bank' in self.df.columns:
                edge_attrs['to_bank'] = row['To Bank']
            if 'Payment Currency' in self.df.columns:
                edge_attrs['currency'] = row['Payment Currency']
            
            self.G.add_edge(source_node, target_node, **edge_attrs)
            edges_added += 1
            
            # Afficher la progression pour les grands fichiers
            if edges_added % 100000 == 0:
                print(f"   {edges_added} edges ajoutés...")
        
        print(f"✅ Graphe créé: {self.G.number_of_nodes()} nœuds, {self.G.number_of_edges()} edges")
        
        # Afficher quelques statistiques
        laundering_edges = sum(1 for _, _, data in self.G.edges(data=True) if data['is_laundering'])
        print(f"📊 Statistiques: {laundering_edges} edges de blanchiment ({laundering_edges/self.G.number_of_edges()*100:.2f}%)")
        
        return self.G
    
    def get_labeled_edges(self):
        """Retourne les edges avec leurs labels"""
        if self.G is None:
            print("❌ Graphe non construit. Appelez build_graph() d'abord.")
            return None
            
        edges_data = []
        for u, v, data in self.G.edges(data=True):
            edge_info = {
                'source': u,
                'target': v,
                'amount': data['amount'],
                'is_laundering': data['is_laundering']
            }
            
            # Ajouter les champs optionnels
            if 'timestamp' in data:
                edge_info['timestamp'] = data['timestamp']
            if 'from_bank' in data:
                edge_info['from_bank'] = data['from_bank']
            if 'to_bank' in data:
                edge_info['to_bank'] = data['to_bank']
                
            edges_data.append(edge_info)
            
        return pd.DataFrame(edges_data)