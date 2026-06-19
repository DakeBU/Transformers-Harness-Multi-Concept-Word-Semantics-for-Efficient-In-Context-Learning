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
from Demo_Functions import plot_loss_proj_w2v_onehead_log_Kb, plot_loss_generation_w2v_onehead_Kb, plot_attention_maps_w2v_onehead_Kb, print_epoch_stats_w2v_onehead_Kb, record_directions_w2v_onehead_Kb, record_memory_lengths_over_epochs_w2v_onehead_Kb, plot_projection_statistics_w2v_onehead_Kb, plot_gradient_statistics_w2v_onehead_Kb, plot_projection_statistics_w2v_onehead_log_Kb, plot_gradient_statistics_w2v_onehead_log_Kb

matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42
matplotlib.rcParams['font.size'] = 16

class Transformer(torch.nn.Module):
    def __init__(self, m_model, d_model, sigma_0, sigma_1):
        super(Transformer, self).__init__()
        self.m_model = m_model
        self.d_model = d_model
        # initial_value = torch.randn((d_model, d_model)) * sigma_0
        initial_value = torch.eye((d_model)) * sigma_0
        # Initialize the weights
        # self.W_O = torch.nn.Parameter(torch.eye(d_model) * (1), requires_grad=False)
        self.W_O = torch.nn.Parameter(torch.randn(d_model, d_model) * sigma_1, requires_grad=True)
        self.W_K = torch.nn.Parameter(initial_value, requires_grad=True)
        self.W_Q = torch.nn.Parameter(initial_value, requires_grad=True)
        
        self.relu = nn.ReLU()
        self.attention_weights = []  # Store attention weights for the first layer

    def forward(self, X):
        device = X.device
        
        Current_length = X.size(1)
    
        # Step 2: Compute X_hat with causal attention
        X_hat = torch.zeros(X.size(0), Current_length - 1, self.d_model, device=device)

        attn_scores_list = []  # Store per-head attention scores for head 0

        KX = torch.matmul(X[:, :-1, :], self.W_K).permute(0, 2, 1)  # Shape: batch x d x (Current_Length-1)
        QX = torch.matmul(X[:, :-1, :], self.W_Q)  # Shape: batch x (Current_Length-1) x d
        attn_scores = torch.matmul(QX, KX)  # Shape: batch x (Current_Length-1) x (Current_Length-1)
        softmax_weights = F.softmax(attn_scores, dim=-1)  # Shape: batch x (Current_Length-1) x (Current_Length-1)
        X_hat += torch.matmul(softmax_weights, torch.matmul(X[:, :-1, :], self.W_O))  # Shape: batch x (Current_Length-1) x d
        attn_scores_list.append(softmax_weights.detach().cpu())  # Save per-head attention weights

        # X_hat = self.relu(X_hat)
        # Store attention weights for layer 0 (average over heads and batch)
        avg_attn_scores = torch.stack(attn_scores_list).mean(dim=0).mean(dim=0)  # Average over batch and heads
        self.attention_weights.append(avg_attn_scores)

        # Step 1: Compute h_hat_{J+1} as per the second equation
        h_hat_J_plus_1 = torch.zeros(X.size(0), self.d_model, device=device)  # Batch_size x d

        h_hat_J_plus_1 = X[:, -1, :]

        # h_hat_J_plus_1 = F.normalize(h_hat_J_plus_1, p=2, dim=-1)

        # Step 3: Final h_J_plus_1 as per the third equation
        X_hat_last = X_hat[:, -1, :]
        X_hat_last = F.normalize(X_hat_last, p=2, dim=-1)  # Layer-wise L2 normalization
        h_J_plus_1 = (X_hat_last + h_hat_J_plus_1) / (self.m_model)  # Batch_size x d
        return h_J_plus_1

def generate_dictionary_U(d, K, u, b_label):
    # U = torch.zeros(d, K + 1)
    U = torch.zeros(d, K * 2)
    for i in range(K):
        column = torch.zeros(d)
        column[i % d] = u
        U[:, i] = column
        label_vector = torch.zeros(d) # K concepts have (up to) K different low-level concepts
        label_vector[(i+K)%d] = b_label
        U[:, i+K] = label_vector        
    # label_vector = torch.zeros(d) # K concepts have one shared concept
    # label_vector[K] = b_label
    # U[:, K] = label_vector
    return U  # (d, K+1)

def Dataset_w2v(U, K, J, d, n, sigma_p, device):
    U = U.to(device)
    
    k = torch.randint(low=0, high=K, size=(n,), device=device)  # (n, )
    prompt = torch.zeros(n, 2*J+2, d, device=device)  # (n, 2J+2, d)
    idx = torch.randint(low=0, high=2, size=(J+1, n), device=device)  # (J+1, n)
    e = 2 * idx - 1  # (J+1, n), converting to [-1, 1]
    # One-shared label vector
    # b = (U[:, K+k].T).unsqueeze(0).repeat(n, 1)  # (n, d)
    # K different label vector
    b = (U[:, K+k].T) # (n, d)
    noise = (torch.randn(n, d, device=device) * sigma_p)
    for j in range(J+1):
        prompt[:, 2*j+1, :] = e[j, :].unsqueeze(-1).repeat(1, d) * b # (n, d) element-wise product
        prompt[:, 2*j+1, :] += noise
        prompt[:, 2*j, :] = prompt[:, 2*j+1, :] + U[:, k].T  # (n, d)
        prompt[:, 2*j, :] += noise
    
    idx_labels = idx[-1, :]  # (n,)
    idx_labels = idx_labels + (5*k + 3)
    return prompt, idx_labels, noise

def main():
    # Generate dictionary matrix U
    U = generate_dictionary_U(d, K, u, b_label).to(device)
    
    # Generate prompt w
    w, _, noise = Dataset_w2v(U, K, J_tr, d, n, sigma_p, device=device)
    
    # Convert documents to training dataset
    dataset = TensorDataset(w)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, drop_last=False)
        
    # Create test dataset
    w_test, idx_test_in_U_new, noise_test = Dataset_w2v(U, K, L, d, n_test, sigma_p, device=device)
    test_dataset = TensorDataset(w_test)
    test_dataloader = DataLoader(test_dataset, batch_size=n_test, shuffle=False, num_workers=0)

    # Initialize Transformer model
    model = Transformer(m, d, sigma_0, sigma_1).to(device)

    directions, U_new = record_directions_w2v_onehead_Kb(U, K, d)
    U_new = U_new.to(device)
    recorded_matrices = {
        'W_K': {dir: {'avg': [], 'min': [], 'max': []} for dir in directions.keys()},
        'W_Q': {dir: {'avg': [], 'min': [], 'max': []} for dir in directions.keys()},
        'W_O': {dir: {'avg': [], 'min': [], 'max': []} for dir in directions.keys()}
    }
    
    # Initialize dictionary to store gradients over epochs
    gradient_info = {key: [] for key in recorded_matrices.keys()}
    current_epoch = 0
    learning_rate = 2/ (weight_decay * (current_epoch + gamma))
    # Define loss function and optimizer
    optimizer = optim.SGD(model.parameters(), lr=learning_rate)

    # Train Transformer model
    
    training_losses = []
    ICL_zero_one_losses = []
    reconstruction_losses = []
    attention_maps = []

    # Training loop
    for batch in dataloader:
        current_epoch += 1

        # Setting the decaying learning rate
        lr_decay = 2/ (weight_decay * (current_epoch + gamma))
        for param_group in optimizer.param_groups:
            param_group['lr'] = lr_decay

        inputs = batch[0].to(device)

        model.train()
        optimizer.zero_grad()

        model.attention_weights = []

        # Forward pass
        outputs = model(inputs[:, :-1, :])
        predictions = outputs
        target = inputs[:, -1, :]
        
        X_pred = torch.einsum('nd, nd->n', target, predictions)

        # Cross-entropy
        product_pred = torch.exp(U_new.T @ predictions.T)
        product_pred = torch.sum(product_pred, dim=0)
        log_product_pred = torch.log(product_pred)
        loss = log_product_pred - X_pred

        loss = loss.sum()
        # Regularizing the loss
        loss += 0.5 * weight_decay * (model.W_O.norm() ** 2 + model.W_Q.norm() ** 2 + model.W_K.norm() ** 2)
        
        # Backward pass
        loss.backward()

        # # Normalize gradients
        # for param in model.parameters():
        #     if param.grad is not None:
        #         param.grad.data = param.grad.data / (param.grad.data.norm())

        # Optimization step
        optimizer.step()

        recorded_matrices, stats_per_matrix, gradient_info = record_memory_lengths_over_epochs_w2v_onehead_Kb(directions, model, recorded_matrices, gradient_info)
        training_loss = loss.item() / len(dataloader)
        training_losses.append(training_loss)

        # Store attention maps at the end of the epoch
        attention_maps.append(model.attention_weights)

        model.attention_weights = []
        # Evaluation step
        model.eval()

        # labels = torch.stack((-U[:,-1], U[:,-1]), dim=-1) # (d, 2)
        labels = U_new
        with torch.no_grad():
            for batch in test_dataloader:
                inputs = batch[0]
                model.eval()
                outputs = model(inputs[:, :-1, :])
                predictions = outputs
                log_probs = torch.matmul(outputs, labels)
                current_idx = torch.argmax(log_probs, dim=-1) # (n_test)
                ICL_zero_one_accuracy = (idx_test_in_U_new==current_idx).sum().item() / n_test

        ICL_zero_one_losses.append(1-ICL_zero_one_accuracy)
        
        print_epoch_stats_w2v_onehead_Kb(current_epoch, stats_per_matrix, num_epochs, training_loss, ICL_zero_one_accuracy, gradient_info)
        
    learning_rate = lr_decay
    # # Plot 0-1 loss over epochs
    # # Plot the evolution of projection lengths
    # plot_projection_evolution(recorded_matrices, u, K, T, O, d, H_0, H_1, sigma_0, sigma_1, num_epochs)
    plot_loss_proj_w2v_onehead_log_Kb(training_losses, ICL_zero_one_losses, recorded_matrices, u, b_label, sigma_p, d, K, J_tr, L, learning_rate, batch_size, num_epochs, gamma, weight_decay, OOD, repeat)
    # Plot the evolution statistics of projection lengths
    # plot_projection_statistics_w2v_onehead_Kb(recorded_matrices, u, b_label, sigma_p, d, K, J_tr, L, learning_rate, batch_size, num_epochs, gamma, weight_decay)
    # # Plot the log evolution statistics of projection lengths
    # plot_projection_statistics_w2v_onehead_log_Kb(recorded_matrices, u, b_label, sigma_p, d, K, J_tr, L, learning_rate, batch_size, num_epochs, gamma, weight_decay)
    # # # Plot gradient statistics over epochs
    # plot_loss_generation_w2v_onehead_Kb(training_losses, ICL_zero_one_losses, u, b_label, sigma_p, d, K, J_tr, L, learning_rate, batch_size, num_epochs, gamma, weight_decay)
    
    # # Plot attention maps
    # plot_attention_maps_w2v_onehead(attention_maps, u, b_label, d, K, J_tr, L, learning_rate, batch_size, num_epochs)
    
    # plot_gradient_statistics_w2v_onehead_Kb(gradient_info, u, b_label, sigma_p, d, K, J_tr, L, learning_rate, batch_size, num_epochs, gamma, weight_decay)
    # plot_gradient_statistics_w2v_onehead_log_Kb(gradient_info, u, b_label, sigma_p, d, K, J_tr, L, learning_rate, batch_size, num_epochs, gamma, weight_decay)
    print("Pretraining finished.")

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    CUDA_LAUNCH_BLOCKING=1
    u = 1
    b_label = 1
    L = 8  # Number of tokens in demonstration for In-Context Learning Tasks
    K = 3  # Number of topics (second-layer non-terminal symbols)
    J_tr = 4
    d = 3000 # Reparameterization dimension of data
    gamma = 200000
    weight_decay = 0.0002
    m = 1 # Certain dimension
    n_test = 200 # Number of test times to check whether the model can generate plausible content, associating correct memory
    sigma_0 = 0.01
    sigma_1 = 0.001
    sigma_p = 0.001
    batch_size = 16
    learning_rate = 0.05
    num_epochs = 200
    n = num_epochs * batch_size  # Number of documents to generate
    # OOD Type
    OOD = 'ID' # 'ID'; 'OOD1'; 'OOD2'; 'OOD3'
    partition_OOD2 = 0.8
    repeat = 10
    main()