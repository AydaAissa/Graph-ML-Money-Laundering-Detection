# Project Summary: Money Laundering Link Prediction

This document summarizes the entire project, including the data pipeline, feature engineering, models used, and key hyperparameters. It is designed to help you explain the technical details of the project.

## 1. Project Overview
The goal of this project is to predict illicit money laundering relationships between accounts using Graph Machine Learning. We model the data as a graph where accounts are nodes and transactions are edges. We compare three approaches:
1.  **Classic Machine Learning** with Heuristic Features.
2.  **Classic Machine Learning** with Shallow Embeddings (Node2Vec).
3.  **Deep Learning** with Graph Neural Networks (GNNs).

## 2. Data Pipeline (`data_loader.py`)
The data pipeline transforms raw transaction logs into a graph structure suitable for machine learning.

*   **Input**: CSV file containing transaction data (`Account`, `Account.1`, `Amount Paid`, `Is Laundering`).
*   **Graph Construction**:
    *   **Aggregation**: Multiple transactions between the same two accounts are aggregated into a single undirected edge.
    *   **Edge Attributes**: We calculate `Sum`, `Mean`, and `Count` of the transaction amounts, and take the `Max` of the `Is Laundering` flag (if any transaction is laundering, the link is labeled as laundering).
*   **Negative Sampling**: Since the dataset only contains existing transactions (positive edges), we generate "negative samples" (non-existent edges) to train the models to distinguish between real and fake links. We use a **1:1 ratio** (equal number of positive and negative edges).
*   **Train/Test Split**: The edges are split into **80% Training** and **20% Testing**.

## 3. Feature Engineering
We use different feature engineering strategies depending on the model.

### A. Heuristic Features (for Classic ML)
Implemented in `features.py`. These are "hand-crafted" topological features:
*   **Jaccard Coefficient**: Measures similarity between neighbors.
*   **Adamic-Adar Index**: Similar to Jaccard but penalizes high-degree neighbors.
*   **Preferential Attachment**: Product of node degrees (popular nodes connect to popular nodes).
*   **Common Neighbors**: Count of shared neighbors.

### B. Node Features (for GNNs)
Implemented in `train_gnn.py`. Since GNNs need initial node features, we compute them from the graph structure:
*   **Degree**: Number of connections.
*   **Log(Degree)**: Log-scaled degree.
*   **PageRank**: Measure of node importance.
*   **Clustering Coefficient**: Measure of how connected a node's neighbors are.
*   **Transaction Stats**: Log(Total Amount) and Log(Number of Transactions) for adjacent edges.
*   *Note: All features are normalized (mean=0, std=1).*

## 4. Methods & Models

### A. Classic Machine Learning (`classic_ml.py`)
We train these models using the Heuristic Features described above.
*   **Logistic Regression**: A linear baseline.
*   **Random Forest**: A powerful non-linear ensemble method.

### B. Shallow Embeddings (`shallow_embeddings.py`)
*   **Node2Vec**: A random-walk based method to learn vector representations (embeddings) for nodes.
*   **Pipeline**:
    1.  Train Node2Vec on the training graph.
    2.  Generate node embeddings.
    3.  Compute edge features using the **Hadamard product** (element-wise multiplication) of the two node embeddings.
    4.  Train Logistic Regression and Random Forest on these embedding features.

### C. Graph Neural Networks (GNNs) (`gnn_models.py`)
We use PyTorch Geometric (PyG) for deep learning on graphs.
*   **GCN (Graph Convolutional Network)**:
    *   Aggregates information from neighbors using a fixed normalization.
    *   **Architecture**: 2 GCN Layers -> ReLU Activation.
*   **GAT (Graph Attention Network)**:
    *   Uses attention mechanisms to weigh the importance of different neighbors.
    *   **Architecture**: 2 GAT Layers. Layer 1 has **2 attention heads**, Layer 2 has **1 attention head**.
*   **Decoder**: We use a dot-product decoder (similar to Cosine Similarity) to predict the probability of a link between two nodes based on their learned embeddings.

## 5. Hyperparameters
Key settings used in the project:

| Model / Method | Parameter | Value | Description |
| :--- | :--- | :--- | :--- |
| **Node2Vec** | `embedding_dim` | 64 | Size of the vector for each node. |
| | `epochs` | 5 | Number of training passes. |
| | `workers` | 1 | Number of parallel threads (set to 1 for stability). |
| **GNNs (GCN/GAT)** | `hidden_channels` | 32 | Size of hidden layers. |
| | `out_channels` | 16 | Size of final node embedding. |
| | `learning_rate` | 0.01 | Step size for the optimizer. |
| | `epochs` | 50 | Number of training iterations. |
| | `optimizer` | Adam | Adaptive optimization algorithm. |
| | `loss_function` | BCEWithLogitsLoss | Binary Cross Entropy (standard for binary classification). |
| **Classic ML** | `RF n_estimators` | 100 | Number of trees in Random Forest. |
| | `LR max_iter` | 1000 | Max iterations for Logistic Regression convergence. |

## 6. Evaluation Metrics
We evaluate all models using the following metrics on the Test Set:
*   **AUC (Area Under ROC Curve)**: General performance measure (0.5 = random, 1.0 = perfect).
*   **AP (Average Precision)**: Good for imbalanced datasets (focuses on positive class).
*   **Accuracy**: Percentage of correct predictions.
*   **F1-Score**: Harmonic mean of Precision and Recall.
