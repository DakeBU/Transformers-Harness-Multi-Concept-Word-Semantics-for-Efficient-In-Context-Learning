import os
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib
from torch.optim.lr_scheduler import MultiStepLR
import torch.nn.functional as F
from Demo_Functions import plot_loss_generation_w2v, plot_attention_maps_w2v, print_epoch_stats_w2v, record_directions_w2v, record_memory_lengths_over_epochs_w2v, plot_projection_statistics_w2v

matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42
matplotlib.rcParams['font.size'] = 16

class Transformer(torch.nn.Module):
    def __init__(self, m_model, d_model, sigma_0, sigma_1):
        super(Transformer, self).__init__()
        self.m_model = m_model
        self.d_model = d_model
        # initial_value_0 = torch.randn((d_model, d_model)) * sigma_0
        # initial_value_1 = torch.randn((d_model, d_model)) * sigma_0
        initial_value_0 = torch.eye((d_model)) * sigma_0
        initial_value_1 = torch.eye((d_model)) * sigma_0
        # Initialize the weights
        # self.W_O_0 = torch.nn.Parameter(torch.eye(d_model) * (1), requires_grad=False)
        self.W_O_0 = torch.nn.Parameter(torch.randn(d_model, d_model) * sigma_1, requires_grad=True)
        self.W_K_0 = torch.nn.Parameter(initial_value_0, requires_grad=True)
        self.W_Q_0 = torch.nn.Parameter(initial_value_0, requires_grad=True)
        
        # self.W_O_1 = torch.nn.Parameter(torch.eye(d_model) * (-1), requires_grad=False)
        self.W_O_1 = torch.nn.Parameter(torch.randn(d_model, d_model) * sigma_1, requires_grad=True)
        self.W_K_1 = torch.nn.Parameter(initial_value_1, requires_grad=True)
        self.W_Q_1 = torch.nn.Parameter(initial_value_1, requires_grad=True)
        
        self.W = torch.nn.Parameter(torch.randn(d_model, d_model) * 1, requires_grad=False)
        self.relu = nn.ReLU()
        self.attention_weights_0 = []  # Store attention weights for the first layer
        self.attention_weights_1 = []  # Store attention weights for the second layer
        
    def forward(self, X):
        device = X.device
        
        Current_length = X.size(1)
    
        # Step 2: Compute X_hat with causal attention
        X_hat = torch.zeros(X.size(0), Current_length - 1, self.d_model, device=device)

        attn_scores_list_0 = []  # Store per-head attention scores for head 0

        KX = torch.matmul(X[:, :-1, :], self.W_K_0).permute(0, 2, 1)  # Shape: batch x d x (Current_Length-1)
        QX = torch.matmul(X[:, :-1, :], self.W_Q_0)  # Shape: batch x (Current_Length-1) x d
        attn_scores = torch.matmul(QX, KX)  # Shape: batch x (Current_Length-1) x (Current_Length-1)
        softmax_weights = F.softmax(attn_scores, dim=-1)  # Shape: batch x (Current_Length-1) x (Current_Length-1)
        X_hat += self.relu(torch.matmul(softmax_weights, torch.matmul(X[:, :-1, :], self.W_O_0)))  # Shape: batch x (Current_Length-1) x d
        attn_scores_list_0.append(softmax_weights.detach().cpu())  # Save per-head attention weights

        # X_hat = self.relu(X_hat)
        # Store attention weights for layer 0 (average over heads and batch)
        avg_attn_scores_0 = torch.stack(attn_scores_list_0).mean(dim=0).mean(dim=0)  # Average over batch and heads
        self.attention_weights_0.append(avg_attn_scores_0)

        attn_scores_list_1 = []  # Store per-head attention scores for head 0

        KX = torch.matmul(X[:, :-1, :], self.W_K_1).permute(0, 2, 1)  # Shape: batch x d x (Current_Length-1)
        QX = torch.matmul(X[:, :-1, :], self.W_Q_1)  # Shape: batch x (Current_Length-1) x d
        attn_scores = torch.matmul(QX, KX)  # Shape: batch x (Current_Length-1) x (Current_Length-1)
        softmax_weights = F.softmax(attn_scores, dim=-1)  # Shape: batch x (Current_Length-1) x (Current_Length-1)
        X_hat += self.relu(torch.matmul(softmax_weights, torch.matmul(X[:, :-1, :], self.W_O_1)))  # Shape: batch x (Current_Length-1) x d
        attn_scores_list_1.append(softmax_weights.detach().cpu())  # Save per-head attention weights

        # X_hat = self.relu(X_hat)
        # Store attention weights for head 1 (average over heads and batch)
        avg_attn_scores_1 = torch.stack(attn_scores_list_1).mean(dim=0).mean(dim=0)  # Average over batch and heads
        self.attention_weights_1.append(avg_attn_scores_1)


        # Step 1: Compute h_hat_{J+1} as per the second equation
        h_hat_J_plus_1 = torch.zeros(X.size(0), self.d_model, device=device)  # Batch_size x d

        h_hat_J_plus_1 = torch.matmul(X[:, -1, :], self.W)

        # Step 3: Final h_J_plus_1 as per the third equation
        h_J_plus_1 = (X_hat[:, -1, :] + h_hat_J_plus_1) / (self.m_model)  # Batch_size x d

        return h_J_plus_1

def generate_dictionary_U(d, K, u, b_label):
    U = torch.zeros(d, K + 1)
    
    for i in range(K):
        column = torch.zeros(d)
        column[i % d] = u
        U[:, i] = column

    U[:, K] = b_label
    
    return U  # (d, K+1)

def Dataset_w2v(U, K, J, d, n, device):
    U = U.to(device)
    
    k = torch.randint(low=0, high=K, size=(n,), device=device)  # (n)
    prompt = torch.zeros(n, 2*J+2, d, device=device)  # (n, 2J+2, d)
    idx = torch.randint(low=0, high=2, size=(J+1, n), device=device)  # (J+1, n)
    e = 2 * idx - 1  # (J+1, n), converting to [-1, 1]
    b = (U[:, K].T).unsqueeze(0).repeat(n, 1)  # (n, d)
    
    for j in range(J+1):
        prompt[:, 2*j+1, :] = e[j, :].unsqueeze(-1).repeat(1, d) * b  # (n, d) element-wise product
        prompt[:, 2*j, :] = prompt[:, 2*j+1, :] + U[:, k].T  # (n, d)
    
    idx_labels = idx[-1, :]  # (n,)
    return prompt, idx_labels

def main():
    # Generate dictionary matrix U
    U = generate_dictionary_U(d, K, u, b_label).to(device)
    
    # Generate prompt w
    w, _ = Dataset_w2v(U, K, J_tr, d, n, device=device)
    
    # Convert documents to training dataset
    dataset = TensorDataset(w)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=False)
        
    # Create test dataset
    w_test, idx_test = Dataset_w2v(U, K, L, d, n_test, device=device)
    test_dataset = TensorDataset(w_test)
    test_dataloader = DataLoader(test_dataset, batch_size=n_test, shuffle=False, num_workers=0)

    # Initialize Transformer model
    model = Transformer(m, d, sigma_0, sigma_1).to(device)

    directions, U_new = record_directions_w2v(U, K, d)
    U_new = U_new.to(device)
    recorded_matrices = {
        'W_K_0': [],
        'W_Q_0': [],
        'W_K_1': [],
        'W_Q_1': []
    }

    # Initialize dictionary to store gradients over epochs
    gradient_info = {key: [] for key in recorded_matrices.keys()}

    # Define loss function and optimizer
    optimizer = optim.SGD(model.parameters(), lr=learning_rate)

    # Train Transformer model
    current_epoch = 0
    training_losses = []
    ICL_zero_one_losses = []

    attention_maps_0 = []
    attention_maps_1 = []

    # Training loop
    for batch in dataloader:
        current_epoch += 1
        inputs = batch[0].to(device)

        model.train()
        optimizer.zero_grad()

        model.attention_weights_0 = []
        model.attention_weights_1 = []

        # Forward pass
        outputs = model(inputs[:, :-1, :])
        predictions = outputs
        target = inputs[:, -1, :]
        
        X_pred = torch.einsum('nd, nd->n', target, predictions)

        # Compute Logistic Loss
        loss = torch.log(1 + torch.exp(-X_pred))

        # # Cross-entropy
        # product_pred = torch.exp(U_new.T @ predictions.T)
        # product_pred = torch.sum(product_pred, dim=0)
        # log_product_pred = torch.log(product_pred)
        # loss = log_product_pred - X_pred
        

        loss = loss.sum()

        # Backward pass and optimization
        loss.backward()
        for name, param in model.named_parameters():
            if "W_K" in name or "W_Q" in name:
                if param.grad is None:
                    print(f"{name} has no gradient.")
        optimizer.step()
        recorded_matrices, stats_per_matrix, gradient_info = record_memory_lengths_over_epochs_w2v(directions, model, recorded_matrices, gradient_info)
        training_loss = loss.item() / len(dataloader)
        training_losses.append(training_loss)

        # Store attention maps at the end of the epoch
        attention_maps_0.append(model.attention_weights_0)
        attention_maps_1.append(model.attention_weights_1)
        model.attention_weights_0 = []
        model.attention_weights_1 = []
        # Evaluation step
        model.eval()

        labels = torch.stack((-U[:,-1], U[:,-1]), dim=-1) # (d, 2)
        with torch.no_grad():
            for batch in test_dataloader:
                inputs = batch[0]
                model.eval()
                outputs = model(inputs[:, :-1, :])
                predictions = outputs
                log_probs = torch.matmul(outputs, labels)
                current_idx = torch.argmax(log_probs, dim=-1) # (n_test)
                ICL_zero_one_accuracy = (idx_test==current_idx).sum().item() / n_test

        ICL_zero_one_losses.append(1-ICL_zero_one_accuracy)
        
        print_epoch_stats_w2v(current_epoch, stats_per_matrix, num_epochs, training_loss, ICL_zero_one_accuracy, gradient_info)
        

    # # Plot 0-1 loss over epochs
    # # Plot the evolution of projection lengths
    # plot_projection_evolution(recorded_matrices, u, K, T, O, d, H_0, H_1, sigma_0, sigma_1, num_epochs)

    # Plot the evolution statistics of projection lengths
    plot_projection_statistics_w2v(stats_per_matrix, u, b_label, d, K, J_tr, L, learning_rate, batch_size, num_epochs)

    # # Plot gradient statistics over epochs
    plot_loss_generation_w2v(training_losses, ICL_zero_one_losses, u, b_label, d, K, J_tr, L, learning_rate, batch_size, num_epochs)
    
    # Plot attention maps
    plot_attention_maps_w2v(attention_maps_0, attention_maps_1, u, b_label, d, K, J_tr, L, learning_rate, batch_size, num_epochs)
    
    # plot_gradient_and_cosines_statistics_w2v(gradient_info, cosine_values, u, K, T, O, d, H_0, H_1, sigma_0, sigma_1, num_epochs)
    print("Pretraining finished.")

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    CUDA_LAUNCH_BLOCKING=1
    u = 1
    b_label = 1
    L = 4  # Number of tokens in demonstration for In-Context Learning Tasks
    K = 4  # Number of topics (second-layer non-terminal symbols)
    J_tr = 3
    m = 1 # Certain dimension
    d = 500 # Reparameterization dimension of data
    n_test = 200 # Number of test times to check whether the model can generate plausible content, associating correct memory
    sigma_0 = 0.01
    sigma_1 = 0.00001
    batch_size = 16
    learning_rate = 0.01
    num_epochs = 100
    n = num_epochs * batch_size  # Number of documents to generate
    main()