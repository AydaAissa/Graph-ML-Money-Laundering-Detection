import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import Linear, Sequential, ReLU, Dropout
from torch_geometric.nn import GINConv, GATConv, global_add_pool, global_mean_pool, global_max_pool

class GIN_MultiGNN(nn.Module):
    """Graph Isomorphism Network avec adaptations Multi-GNN"""
    
    def __init__(self, num_features, num_gnn_layers, n_classes=2, n_hidden=100, 
                 edge_updates=False, edge_dim=1, dropout=0.0, final_dropout=0.5):
        super(GIN_MultiGNN, self).__init__()
        
        self.num_gnn_layers = num_gnn_layers
        self.n_hidden = n_hidden
        self.n_classes = n_classes
        self.dropout = dropout
        self.final_dropout = final_dropout
        self.edge_updates = edge_updates
        
        # Couches de convolution GIN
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
        
        # MLPs pour edge updates
        if self.edge_updates:
            self.emlps = nn.ModuleList()
            for _ in range(num_gnn_layers):
                self.emlps.append(Sequential(
                    Linear(3 * n_hidden, n_hidden), ReLU(), Linear(n_hidden, n_hidden)
                ))
        
        # Classifieur final
        self.mlp = Sequential(
            Linear(n_hidden * 3, 50), ReLU(), Dropout(self.final_dropout),
            Linear(50, 25), ReLU(), Dropout(self.final_dropout),
            Linear(25, n_classes)
        )
    
    def forward(self, x, edge_index, edge_attr=None, batch=None):
        for i, conv in enumerate(self.convs):
            if self.edge_updates and edge_attr is not None:
                src, dst = edge_index
                edge_attr = edge_attr + self.emlps[i](
                    torch.cat([x[src], x[dst], edge_attr], dim=-1)
                ) / 2
            
            x = conv(x, edge_index)
            x = self.batch_norms[i](x)
            x = F.relu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        
        x_mean = global_mean_pool(x, batch)
        x_max = global_max_pool(x, batch)
        x_add = global_add_pool(x, batch)
        x = torch.cat([x_mean, x_max, x_add], dim=1)
        
        x = self.mlp(x)
        return F.log_softmax(x, dim=1)

class GAT_MultiGNN(nn.Module):
    """Graph Attention Network avec adaptations Multi-GNN"""
    
    def __init__(self, num_features, num_gnn_layers, n_classes=2, n_hidden=100, 
                 n_heads=4, edge_updates=False, edge_dim=1, dropout=0.0, final_dropout=0.5):
        super(GAT_MultiGNN, self).__init__()
        
        self.num_gnn_layers = num_gnn_layers
        self.n_hidden = n_hidden
        self.n_classes = n_classes
        self.n_heads = n_heads
        self.dropout = dropout
        self.final_dropout = final_dropout
        self.edge_updates = edge_updates
        
        # Couches GAT
        self.convs = nn.ModuleList()
        
        # Première couche
        self.convs.append(GATConv(
            num_features, n_hidden // n_heads, heads=n_heads, concat=True,
            dropout=dropout, add_self_loops=True, edge_dim=edge_dim if edge_dim > 0 else None
        ))
        
        # Couches intermédiaires
        for _ in range(num_gnn_layers - 1):
            self.convs.append(GATConv(
                n_hidden, n_hidden // n_heads, heads=n_heads, concat=True,
                dropout=dropout, add_self_loops=True, edge_dim=n_hidden if edge_updates else None
            ))
        
        # MLPs pour edge updates
        if self.edge_updates:
            self.emlps = nn.ModuleList()
            for _ in range(num_gnn_layers):
                self.emlps.append(Sequential(
                    Linear(3 * n_hidden, n_hidden), ReLU(), Linear(n_hidden, n_hidden)
                ))
        
        # Classifieur
        self.mlp = Sequential(
            Linear(n_hidden * 3, 50), ReLU(), Dropout(self.final_dropout),
            Linear(50, 25), ReLU(), Dropout(self.final_dropout),
            Linear(25, n_classes)
        )
    
    def forward(self, x, edge_index, edge_attr=None, batch=None):
        for i, conv in enumerate(self.convs):
            if self.edge_updates and edge_attr is not None:
                src, dst = edge_index
                edge_attr = edge_attr + self.emlps[i](
                    torch.cat([x[src], x[dst], edge_attr], dim=-1)
                ) / 2
            
            x = conv(x, edge_index, edge_attr=edge_attr)
            x = F.elu(x)
            x = F.dropout(x, p=self.dropout, training=self.training)
        
        if batch is None:
            batch = torch.zeros(x.size(0), dtype=torch.long, device=x.device)
        
        x_mean = global_mean_pool(x, batch)
        x_max = global_max_pool(x, batch)
        x_add = global_add_pool(x, batch)
        x = torch.cat([x_mean, x_max, x_add], dim=1)
        
        x = self.mlp(x)
        return F.log_softmax(x, dim=1)