import torch
import torch.nn.functional as F
from sklearn.metrics import classification_report, roc_auc_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import os

class EdgeGNNTrainer:
    """Entraîne et évalue les modèles GNN pour classification d'edges"""
    
    def __init__(self, model, device='cpu'):
        self.model = model.to(device)
        self.device = device
        self.train_losses = []
        self.val_losses = []
        self.train_accs = []
        self.val_accs = []
        
    def train_epoch(self, data, edge_label_index, edge_labels, edge_attr, optimizer):
        self.model.train()
        optimizer.zero_grad()
        
        out = self.model(
            data.x.to(self.device),
            data.edge_index.to(self.device),
            edge_label_index.to(self.device),
            edge_attr.to(self.device) if edge_attr is not None else None
        )
        
        loss = F.nll_loss(out, edge_labels.to(self.device))
        loss.backward()
        optimizer.step()
        
        pred = out.argmax(dim=1)
        acc = (pred == edge_labels.to(self.device)).float().mean()
        
        return loss.item(), acc.item()
    
    def evaluate(self, data, edge_label_index, edge_labels, edge_attr):
        self.model.eval()
        with torch.no_grad():
            out = self.model(
                data.x.to(self.device),
                data.edge_index.to(self.device),
                edge_label_index.to(self.device),
                edge_attr.to(self.device) if edge_attr is not None else None
            )
            
            loss = F.nll_loss(out, edge_labels.to(self.device))
            pred = out.argmax(dim=1)
            acc = (pred == edge_labels.to(self.device)).float().mean()
            proba = torch.exp(out[:, 1])
        
        return loss.item(), acc.item(), pred.cpu(), proba.cpu()
    
    def train(self, train_data, train_edge_idx, train_labels, train_edge_attr,
              val_data, val_edge_idx, val_labels, val_edge_attr, 
              epochs=100, lr=0.001, weight_decay=5e-4):
        print(f"\n🚀 Début de l'entraînement ({epochs} epochs)")
        print(f"   Device: {self.device}")
        print(f"   Train edges: {train_edge_idx.size(1)}")
        print(f"   Val edges: {val_edge_idx.size(1)}")
        
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr, weight_decay=weight_decay)
        
        best_val_acc = 0
        patience = 20
        patience_counter = 0
        
        for epoch in range(epochs):
            train_loss, train_acc = self.train_epoch(
                train_data, train_edge_idx, train_labels, train_edge_attr, optimizer
            )
            self.train_losses.append(train_loss)
            self.train_accs.append(train_acc)
            
            val_loss, val_acc, _, _ = self.evaluate(
                val_data, val_edge_idx, val_labels, val_edge_attr
            )
            self.val_losses.append(val_loss)
            self.val_accs.append(val_acc)
            
            if val_acc > best_val_acc:
                best_val_acc = val_acc
                patience_counter = 0
                os.makedirs('../models', exist_ok=True)
                torch.save(self.model.state_dict(), '../models/best_edge_model.pt')
            else:
                patience_counter += 1
            
            if patience_counter >= patience:
                print(f"\n⏹️  Early stopping à l'epoch {epoch+1}")
                break
            
            if (epoch + 1) % 10 == 0:
                print(f"Epoch {epoch+1:03d}: Train Loss={train_loss:.4f}, Train Acc={train_acc:.4f} | "
                      f"Val Loss={val_loss:.4f}, Val Acc={val_acc:.4f}")
        
        print(f"\n✅ Entraînement terminé! Meilleure validation accuracy: {best_val_acc:.4f}")
        self.model.load_state_dict(torch.load('../models/best_edge_model.pt'))
        return best_val_acc
    
    def test(self, test_data, test_edge_idx, test_labels, test_edge_attr):
        print("\n📊 Évaluation sur le test set...")
        test_loss, test_acc, pred, proba = self.evaluate(
            test_data, test_edge_idx, test_labels, test_edge_attr
        )
        
        y_true = test_labels.cpu().numpy()
        y_pred = pred.numpy()
        y_proba = proba.numpy()
        
        print(f"\n🎯 Résultats finaux:")
        print(f"   Test Loss: {test_loss:.4f}")
        print(f"   Test Accuracy: {test_acc:.4f}")
        
        if len(set(y_true)) > 1:  # Check if both classes are present
            print(f"   ROC-AUC: {roc_auc_score(y_true, y_proba):.4f}")
        else:
            print(f"   ROC-AUC: N/A (only one class in test set)")
        
        print("\n📋 Classification Report:")
        print(classification_report(y_true, y_pred, target_names=['Normal', 'Laundering']))
        
        return test_loss, test_acc, y_pred, y_proba
    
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
        ax2.set_title("Courbe d'Accuracy")
        ax2.legend()
        ax2.grid(True, alpha=0.3)
        
        plt.tight_layout()
        os.makedirs('../results', exist_ok=True)
        plt.savefig('../results/training_curves.png', dpi=300, bbox_inches='tight')
        plt.close()
