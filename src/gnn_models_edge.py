import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Linear, Sequential, ReLU, Dropout
from torch_geometric.nn import GINConv, GATConv

class GIN_EdgeClassifier(nn.Module):
    """GIN pour classification d'edges (transactions)"""
    
    def __init__(self, num_features, num_gnn_layers, n_classes=2, n_hidden=100, 
                 edge_updates=False, edge_dim=1, dropout=0.0, final_dropout=0.5):
        super(GIN_EdgeClassifier, self).__init__()
        
        self.num_gnn_layers = num_gnn_layers
        self.n_hidden = n_hidden
        self.n_classes = n_classes
        self.dropout = dropout
        self.final_dropout = final_dropout
        self.edge_updates = edge_updates
        
        # Couches de convolution GIN pour apprendre les embeddings de nœuds
        self.convs = nn.ModuleList()
        self.batch_norms = nn.ModuleList()
        
        # Première couche
        self.convs.append(GINConv(Sequential(
            Linear(num_features, n_hidden), ReLU(), Linear(n_hidden, n_hidden)
        )))
        self.batch_norms.append(nn.BatchNorm1d(n_hidden))
        
        # Couches intermédiaires
        for _ in range(num_gnn_layers - 1):
            self.convs.append(GINConv(Sequential(
                Linear(n_hidden, n_hidden), ReLU(), Linear(n_hidden, n_hidden)
            )))
            self.batch_norms.append(nn.BatchNorm1d(n_hidden))
        
        # Classifieur d'edges: concat(src_emb, dst_emb, edge_attr) -> label
        input_dim = 2 * n_hidden + edge_dim if edge_dim > 0 else 2 * n_hidden
        self.edge_classifier = Sequential(
            Linear(input_dim, n_hidden), ReLU(), Dropout(self.final_dropout),
            Linear(n_hidden, n_hidden // 2), ReLU(), Dropout(self.final_dropout),
            Linear(n_hidden // 2, n_classes)
        )
    
    def forward(self, x, edge_index, edge_label_index, edge_attr=None):
        """
        Args:
            x: Node features [num_nodes, num_features]
            edge_index: Graph structure [2, num_edges]
            edge_label_index: Edges to classify [2, num_edges_to_classify]
            edge_attr: Edge features [num_edges_to_classify, edge_dim]
        """
        # Message passing pour apprendre les embeddings de nœuds
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            x = self.batch_norms[i](x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        
        # Extraire les embeddings pour les edges à classifier
        src_emb = x[edge_label_index[0]]  # Source node embeddings
        dst_emb = x[edge_label_index[1]]  # Destination node embeddings
        
        # Combiner src, dst et edge features
        if edge_attr is not None and edge_attr.size(0) > 0:
            edge_features = torch.cat([src_emb, dst_emb, edge_attr], dim=-1)
        else:
            edge_features = torch.cat([src_emb, dst_emb], dim=-1)
        
        # Classifier les edges
        out = self.edge_classifier(edge_features)
        return F.log_softmax(out, dim=1)

class GAT_EdgeClassifier(nn.Module):
    """GAT pour classification d'edges (transactions)"""
    
    def __init__(self, num_features, num_gnn_layers, n_classes=2, n_hidden=100, 
                 n_heads=4, edge_dim=1, dropout=0.0, final_dropout=0.5):
        super(GAT_EdgeClassifier, self).__init__()
        
        self.num_gnn_layers = num_gnn_layers
        self.n_hidden = n_hidden
        self.n_classes = n_classes
        self.n_heads = n_heads
        self.dropout = dropout
        self.final_dropout = final_dropout
        
        # Couches GAT
        self.convs = nn.ModuleList()
        
        # Première couche
        self.convs.append(GATConv(
            num_features, n_hidden // n_heads, heads=n_heads, concat=True,
            dropout=dropout, add_self_loops=True
        ))
        
        # Couches intermédiaires
        for _ in range(num_gnn_layers - 1):
            self.convs.append(GATConv(
                n_hidden, n_hidden // n_heads, heads=n_heads, concat=True,
                dropout=dropout, add_self_loops=True
            ))
        
        # Classifieur d'edges
        input_dim = 2 * n_hidden + edge_dim if edge_dim > 0 else 2 * n_hidden
        self.edge_classifier = Sequential(
            Linear(input_dim, n_hidden), ReLU(), Dropout(self.final_dropout),
            Linear(n_hidden, n_hidden // 2), ReLU(), Dropout(self.final_dropout),
            Linear(n_hidden // 2, n_classes)
        )
    
    def forward(self, x, edge_index, edge_label_index, edge_attr=None):
        """
        Args:
            x: Node features [num_nodes, num_features]
            edge_index: Graph structure [2, num_edges]
            edge_label_index: Edges to classify [2, num_edges_to_classify]
            edge_attr: Edge features [num_edges_to_classify, edge_dim]
        """
        # Message passing
        for i, conv in enumerate(self.convs):
            x = conv(x, edge_index)
            x = F.elu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        
        # Extraire les embeddings pour les edges à classifier  
        src_emb = x[edge_label_index[0]]
        dst_emb = x[edge_label_index[1]]
        
        # Combiner
        if edge_attr is not None and edge_attr.size(0) > 0:
            edge_features = torch.cat([src_emb, dst_emb, edge_attr], dim=-1)
        else:
            edge_features = torch.cat([src_emb, dst_emb], dim=-1)
        
        # Classifier
        out = self.edge_classifier(edge_features)
        return F.log_softmax(out, dim=1)
