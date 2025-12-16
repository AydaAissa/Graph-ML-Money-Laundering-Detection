import torch
import torch.nn.functional as F
from torch_geometric.data import Data
import numpy as np
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

class GNNTrainer:
    """Entraîne et évalue les modèles GNN"""
    
    def __init__(self, model, device='cpu'):
        self.model = model.to(device)
        self.device = device
        self.train_losses = []
        self.val_losses = []
        self.train_accs = []
        self.val_accs = []
        
    def train_epoch(self, data, optimizer):
        self.model.train()
        optimizer.zero_grad()
        
        out = self.model(
            data.x.to(self.device),
            data.edge_index.to(self.device),
            data.edge_attr.to(self.device) if hasattr(data, 'edge_attr') else None
        )
        
        loss = F.nll_loss(out, data.y.to(self.device))
        loss.backward()
        optimizer.step()
        
        pred = out.argmax(dim=1)
        acc = (pred == data.y.to(self.device)).float().mean()
        
        return loss.item(), acc.item()
    
    def evaluate(self, data):
        self.model.eval()
        with torch.no_grad():
            out = self.model(
                data.x.to(self.device),
                data.edge_index.to(self.device),
                data.edge_attr.to(self.device) if hasattr(data, 'edge_attr') else None
            )
            
            loss = F.nll_loss(out, data.y.to(self.device))
            pred = out.argmax(dim=1)
            acc = (pred == data.y.to(self.device)).float().mean()
            proba = torch.exp(out[:, 1])
        
        return loss.item(), acc.item(), pred.cpu(), proba.cpu()
    
    def train(self, train_data, val_data, epochs=100, lr=0.001, weight_decay=5e-4):
        print(f"\n🚀 Début de l'entraînement ({epochs} epochs)")
        print(f"   Device: {self.device}")
        
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        
        best_val_acc = 0
        patience = 20
        patience_counter = 0
        
        for epoch in range(epochs):
            train_loss, train_acc = self.train_epoch(train_data, optimizer)
            self.train_losses.append(train_loss)
            self.train_accs.append(train_acc)
            
            val_loss, val_acc, _, _ = self.evaluate(val_data)
            self.val_losses.append(val_loss)
            self.val_accs.append(val_acc)
            
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                patience_counter = 0
                torch.save(self.model.state_dict(), 'models/best_model.pt')
            else:
                patience_counter += 1
            
            if patience_counter >= patience:
                print(f"\n⏹️  Early stopping à l'epoch {epoch+1}")
                break
            
            if (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch+1:03d}: Train Loss={train_loss:.4f}, Train Acc={train_acc:.4f} | "
                      f"Val Loss={val_loss:.4f}, Val Acc={val_acc:.4f}")
        
        print(f"\n✅ Entraînement terminé! Meilleure validation accuracy: {best_val_acc:.4f}")
        self.model.load_state_dict(torch.load('models/best_model.pt'))
        return best_val_acc
    
    def test(self, test_data):
        print("\n📊 Évaluation sur le test set...")
        test_loss, test_acc, pred, proba = self.evaluate(test_data)
        
        y_true = test_data.y.cpu().numpy()
        y_pred = pred.numpy()
        y_proba = proba.numpy()
        
        print(f"\n🎯 Résultats finaux:")
        print(f"   Test Loss: {test_loss:.4f}")
        print(f"   Test Accuracy: {test_acc:.4f}")
        print(f"   ROC-AUC: {roc_auc_score(y_true, y_proba):.4f}")
        
        print("\n📋 Classification Report:")
        print(classification_report(y_true, y_pred, target_names=['Normal', 'Laundering']))
        
        self.plot_confusion_matrix(y_true, y_pred)
        return test_loss, test_acc, y_pred, y_proba
    
    def plot_confusion_matrix(self, y_true, y_pred):
        cm = confusion_matrix(y_true, y_pred)
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                    xticklabels=['Normal', 'Laundering'],
                    yticklabels=['Normal', 'Laundering'])
        plt.title('Matrice de Confusion')
        plt.ylabel('Vraie Classe')
        plt.xlabel('Classe Prédite')
        plt.tight_layout()
        plt.savefig('results/confusion_matrix.png', dpi=300, bbox_inches='tight')
        plt.close()
    
    def plot_training_curves(self):
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))
        
        ax1.plot(self.train_losses, label='Train Loss', linewidth=2)
        ax1.plot(self.val_losses, label='Val Loss', linewidth=2)
        ax1.set_xlabel('Epoch')
        ax1.set_ylabel('Loss')
        ax1.set_title('Courbe de Loss')
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        
        ax2.plot(self.train_accs, label='Train Accuracy', linewidth=2)
        ax2.plot(self.val_accs, label='Val Accuracy', linewidth=2)
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Accuracy')
        ax2.set_title('Courbe d\'Accuracy')
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('results/training_curves.png', dpi=300, bbox_inches='tight')
        plt.close()

class ModelComparator:
    """Compare les performances de différents modèles"""
    
    def __init__(self):
        self.results = {}
    
    def add_result(self, model_name, metrics):
        self.results[model_name] = metrics
    
    def plot_comparison(self):
        df = pd.DataFrame(self.results).T
        
        print("\n" + "="*80)
        print("📊 COMPARAISON DES MODÈLES")
        print("="*80)
        print(df.to_string())
        print("="*80)
        
        fig, ax = plt.subplots(figsize=(12, 6))
        metrics_to_plot = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
        x = np.arange(len(self.results))
        width = 0.15
        
        for i, metric in enumerate(metrics_to_plot):
            values = [self.results[model][metric] for model in self.results.keys()]
            ax.bar(x + i * width, values, width, label=metric.upper())
        
        ax.set_xlabel('Modèles')
        ax.set_ylabel('Score')
        ax.set_title('Comparaison des Performances')
        ax.set_xticks(x + width * 2)
        ax.set_xticklabels(self.results.keys(), rotation=45, ha='right')
        ax.legend()
        ax.grid(True, alpha=0.3, axis='y')
        
        plt.tight_layout()
        plt.savefig('results/models_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()

def create_subgraph(data, edge_indices):
    """Crée un sous-graphe à partir d'indices d'edges"""
    return Data(
        x=data.x,
        edge_index=data.edge_index[:, edge_indices],
        edge_attr=data.edge_attr[edge_indices] if hasattr(data, 'edge_attr') else None,
        y=data.y[edge_indices]
    )