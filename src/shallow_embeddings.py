import pandas as pd
import numpy as np
from gensim.models import Word2Vec

class Node2VecEmbedder:
    """Génère des embeddings avec Node2Vec"""
    
    def __init__(self, dimensions=128, walk_length=30, num_walks=200, p=1, q=1):
        self.dimensions = dimensions
        self.walk_length = walk_length
        self.num_walks = num_walks
        self.p = p
        self.q = q
        self.embeddings = None
        
    def fit(self, G):
        """Génère les embeddings"""
        print(f"\n🚶 Génération des embeddings Node2Vec (dim={self.dimensions})...")
        
        try:
            from node2vec import Node2Vec
            
            node2vec = Node2Vec(
                G, dimensions=self.dimensions, walk_length=self.walk_length,
                num_walks=self.num_walks, p=self.p, q=self.q, workers=4, quiet=True
            )
            
            model = node2vec.fit(window=10, min_count=1, batch_words=4)
            self.embeddings = {node: model.wv[str(node)] for node in G.nodes()}
            print(f"✅ Embeddings générés pour {len(self.embeddings)} nœuds")
            return self.embeddings
            
        except ImportError:
            print("⚠️ node2vec n'est pas installé. Installation: pip install node2vec")
            return None

class DeepWalkEmbedder:
    """Génère des embeddings avec DeepWalk"""
    
    def __init__(self, dimensions=128, walk_length=80, num_walks=10):
        self.dimensions = dimensions
        self.walk_length = walk_length
        self.num_walks = num_walks
        self.embeddings = None
        
    def random_walk(self, G, start_node):
        """Effectue un random walk"""
        walk = [start_node]
        for _ in range(self.walk_length - 1):
            neighbors = list(G.neighbors(walk[-1]))
            if len(neighbors) > 0:
                walk.append(np.random.choice(neighbors))
            else:
                break
        return walk
    
    def fit(self, G):
        """Génère les embeddings"""
        print(f"\n🚶 Génération des embeddings DeepWalk (dim={self.dimensions})...")
        
        walks = []
        nodes = list(G.nodes())
        
        for _ in range(self.num_walks):
            np.random.shuffle(nodes)
            for node in nodes:
                walk = self.random_walk(G, node)
                walks.append([str(n) for n in walk])
        
        model = Word2Vec(walks, vector_size=self.dimensions, window=10, 
                        min_count=0, sg=1, workers=4)
        
        # Keep node IDs as strings (they are account IDs like '8001533D0')
        self.embeddings = {node: model.wv[node] for node in model.wv.index_to_key}
        print(f"✅ Embeddings générés pour {len(self.embeddings)} nœuds")
        return self.embeddings

def combine_features_with_embeddings(edge_features, node_embeddings):
    """Combine les features classiques avec les embeddings"""
    print("\n🔗 Combinaison features classiques + embeddings...")
    
    embed_dim = len(list(node_embeddings.values())[0])
    combined = edge_features.copy()
    
    for i in range(embed_dim):
        combined[f'src_embed_{i}'] = combined['source'].map(
            lambda x: node_embeddings.get(x, np.zeros(embed_dim))[i]
        )
        combined[f'tgt_embed_{i}'] = combined['target'].map(
            lambda x: node_embeddings.get(x, np.zeros(embed_dim))[i]
        )
    
    print(f"✅ Dataset enrichi: {len(combined.columns)} features totales")
    return combined