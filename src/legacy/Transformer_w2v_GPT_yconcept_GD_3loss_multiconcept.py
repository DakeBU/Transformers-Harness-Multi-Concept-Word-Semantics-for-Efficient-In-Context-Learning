import os
os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from torch.optim.lr_scheduler import MultiStepLR
import torch.nn.functional as F
# from Demo_Functions import record_memory_lengths_over_epochs_w2v_onehead_Kb_ycontaina, print_epoch_stats_w2v_onehead_Kb_ycontaina, record_directions_w2v_onehead_Kb_ycontaina, plot_one_sigmaerr_loss_coefficients_dynamics_ycontaina
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42
matplotlib.rcParams['font.size'] = 16
# Function to create directory if it doesn't exist

def create_dir_if_not_exists(directory):
    if not os.path.exists(directory):
        os.makedirs(directory)

def record_memory_lengths_over_epochs_w2v_onehead_Kb_ycontaina(directions, model, recorded_matrices, gradient_info):
    # Initialize recorded_matrices structure if it's empty
    if not recorded_matrices:
        recorded_matrices = {
            'W_K': {
                f'{a}_KQ_{b}': {'avg': [], 'min': [], 'max': []}
                for a in ['xf', 'b_k'] for b in ['xf', 'b_k']
            },
            'W_O': {
                dir: {'avg': [], 'min': [], 'max': []}
                for dir in directions.keys()
            }
        }


    # Initialize stats_per_matrix for each direction (used temporarily during each epoch)
    stats_per_matrix = {
        'W_K': {f'{a}_KQ_{b}': {'avg': 0, 'min': float('inf'), 'max': float('-inf')} 
                 for a in ['xf', 'b_k'] for b in ['xf', 'b_k']},
        'W_O': {direction: {'avg': 0, 'min': float('inf'), 'max': float('-inf')} for direction in directions.keys()}
    }

    # Loop over model parameters to compute projections for each matrix
    for name, W_matrix in model.named_parameters():
        key = name.split('.')[0]  # Get the key (e.g., 'W_K', 'W_O')

        # Only process 'W_K' and 'W_O' matrices
        if key == 'W_K' or key == 'W_O':
            # For W_K, compute (W_K a)^T (W_Q b) for a, b in ['xf', 'b_k']
            if key == 'W_K':
                proj_lengths = {f'{a}_KQ_{b}': [] for a in ['xf', 'b_k'] for b in ['xf', 'b_k']}
                
                # Compute (W_K a)^T (W_K b) for a, b in ['xf', 'b_k']
                for k in range(len(directions['xf'])):
                    for a in ['xf', 'b_k']:
                        for b in ['xf', 'b_k']:
                            proj = torch.matmul(W_matrix, directions[a][k]) @ torch.matmul(model.state_dict()['W_Q'], directions[b][k]).T
                            proj_length = proj.item()
                            proj_lengths[f'{a}_KQ_{b}'].append(proj_length)

                # Store average, min, max projection lengths for each direction
                for dir_pair in proj_lengths.keys():
                    avg_proj_length = np.mean(proj_lengths[dir_pair])
                    min_proj_length = np.min(proj_lengths[dir_pair])
                    max_proj_length = np.max(proj_lengths[dir_pair])
                    stats_per_matrix[key][dir_pair]['avg'] = avg_proj_length
                    stats_per_matrix[key][dir_pair]['min'] = min_proj_length
                    stats_per_matrix[key][dir_pair]['max'] = max_proj_length

                # Append projection lengths for all directions in this epoch to recorded_matrices
                for dir_pair in proj_lengths.keys():
                    recorded_matrices[key][dir_pair]['avg'].append(stats_per_matrix[key][dir_pair]['avg'])
                    recorded_matrices[key][dir_pair]['min'].append(stats_per_matrix[key][dir_pair]['min'])
                    recorded_matrices[key][dir_pair]['max'].append(stats_per_matrix[key][dir_pair]['max'])

            # For 'W_O', store projections as before
            elif key == 'W_O':
                proj_lengths = {direction: [] for direction in directions.keys()}
                for k in range(len(directions['xf'])):
                    for direction in directions.keys():
                        projection = torch.matmul(W_matrix, directions[direction][k])
                        proj_length = torch.norm(projection, p=2).item()
                        proj_lengths[direction].append(proj_length)

                for direction in directions.keys():
                    avg_proj_length = np.mean(proj_lengths[direction])
                    min_proj_length = np.min(proj_lengths[direction])
                    max_proj_length = np.max(proj_lengths[direction])
                    stats_per_matrix[key][direction]['avg'] = avg_proj_length
                    stats_per_matrix[key][direction]['min'] = min_proj_length
                    stats_per_matrix[key][direction]['max'] = max_proj_length

                for direction in directions.keys():
                    recorded_matrices[key][direction]['avg'].append(stats_per_matrix[key][direction]['avg'])
                    recorded_matrices[key][direction]['min'].append(stats_per_matrix[key][direction]['min'])
                    recorded_matrices[key][direction]['max'].append(stats_per_matrix[key][direction]['max'])

    # Record gradient norms for each parameter
    for name, param in model.named_parameters():
        if param.grad is not None:
            param_norm = param.grad.norm(2).item()
            gradient_info[name].append(param_norm)
        else:
            print(f"Warning: {name}'s gradient is {param.grad}!")

    # Return updated recorded_matrices and stats_per_matrix (used for other functions if needed)
    return recorded_matrices, stats_per_matrix, gradient_info

def print_epoch_stats_w2v_onehead_Kb_ycontaina(current_epoch, stats_per_matrix, num_epochs, training_loss, ICL_zero_one_accuracy, QA_zero_one_accuracy, QA_ICL_zero_one_accuracy, gradient_info):
    print(f"Epoch [{current_epoch + 1}/{num_epochs}], Training Loss: {training_loss:.4f}, "
          f"ICL Zero-One Accuracy: {ICL_zero_one_accuracy:.4f}, "
          f"QA Zero-One Accuracy: {QA_zero_one_accuracy:.4f}, "
          f"QA ICL Zero-One Accuracy: {QA_ICL_zero_one_accuracy:.4f}")
    # Print gradient info if needed
    for key, values in gradient_info.items():
        print(f"{key} Gradient: {values[-1]}")
    # Print Projection Lengths for all matrices (avg, min, max for {a}_KQ_{b} for W_K and directions for W_O)
    print("\nProjection Lengths:")
    for matrix, directions_stats in stats_per_matrix.items():
        print(f"{matrix} Projections:")
        if matrix == 'W_K':
            # For 'W_K', print projections in {a}_KQ_{b} format
            for direction_pair, stats in directions_stats.items():
                print(f"  {direction_pair}: Avg = {stats['avg']:.4f}, Min = {stats['min']:.4f}, Max = {stats['max']:.4f}")
        elif matrix == 'W_O':
            # For 'W_O', print projections for each direction ('xf', 'b_k', etc.)
            for direction, stats in directions_stats.items():
                print(f"  {direction}: Avg = {stats['avg']:.4f}, Min = {stats['min']:.4f}, Max = {stats['max']:.4f}")

    # Print Gradient Norms
    print("\nGradient Norms:")
    for matrix, gradient_norms in gradient_info.items():
        print(f"  {matrix}: {gradient_norms[-1]:.4f}")

def record_directions_w2v_onehead_Kb_ycontaina(U, K, d, K_irre, x_a):
    directions = {
        # 'y_plus': [],
        # 'y_minus':[],
        'b_k': [],
        'xf': []
    }

    U_new = torch.zeros(d, 7*K+K_irre)

    for k in range(K):
        xf_k = U[:, k] # -a_k
        b_k = U[:, k+K]
        x_plus_k = x_a * U[:, k] + b_k
        x_minus_k = x_a * U[:, k] - b_k
        y_plus_k = U[:, k] + b_k
        y_minus_k = U[:, k] - b_k

        x_plus_k = x_plus_k / torch.norm(x_plus_k, p=2)
        x_minus_k = x_minus_k / torch.norm(x_minus_k, p=2)
        y_plus_k = y_plus_k / torch.norm(y_plus_k, p=2)
        y_minus_k = y_minus_k / torch.norm(y_minus_k, p=2)
        xf_k = xf_k / torch.norm(xf_k, p=2)
        b_k = b_k / torch.norm(b_k, p=2)

        U_new[:, 7*k] = -b_k
        U_new[:, 7*k + 1] = b_k
        U_new[:, 7*k + 2] = xf_k
        U_new[:, 7*k + 3] = y_minus_k
        U_new[:, 7*k + 4] = y_plus_k
        U_new[:, 7*k + 5] = x_minus_k
        U_new[:, 7*k + 6] = x_plus_k        


        # directions['y_plus'].append(y_plus_k)
        # directions['y_minus'].append(y_minus_k)
        directions['xf'].append(xf_k)
        directions['b_k'].append(b_k)

    for k in range(K_irre):
        U_new[:, 7*K+k] = U[:, 2*K+k] / torch.norm(U[:, 2*K+k], p=2)

    return directions, U_new

def plot_one_sigmaerr_loss_coefficients_dynamics_ycontaina(
    train_loss_mean, train_loss_std, test_loss_mean, test_loss_std,
    QA_test_loss_mean, QA_test_loss_std, QA_prompt_loss_mean, QA_prompt_loss_std,
    recorded_matrices_mean, recorded_matrices_std, u, b_label, sigma_p, d, K, J_tr, L, 
    learning_rate, batch_size, num_epochs, gamma, weight_decay, OOD, repeat, q, q_O, sigma_0, sigma_1, M):
    
    def plot_stats(ax, stats_data_mean, stats_data_std, direction, color_map, marker_style, label):
        epochs = np.arange(1, num_epochs + 1)
        avg_values_mean = []
        avg_values_std = []
        for epoch in range(num_epochs):
            avg_values_mean.append(stats_data_mean['avg'][epoch])
            avg_values_std.append(stats_data_std['avg'][epoch])

        avg_values_mean = np.array(avg_values_mean)

        ax.plot(epochs, avg_values_mean, color=color_map(0.6), linestyle='-', label=f'{label}', marker=marker_style[0], linewidth=4)
        ax.fill_between(np.arange(num_epochs), avg_values_mean - avg_values_std, avg_values_mean + avg_values_std,
                        color=color_map(0.6), alpha=0.2)
        ax.set_xlabel('Epoch', fontsize=25)
        ax.set_ylabel('Projection Length', fontsize=25)
    
    # Create a figure with 1 row and 4 columns for the plots
    fig, axes = plt.subplots(1, 4, figsize=(30, 6))  # 1 row, 4 columns

    # Plot Train Loss in the first plot
    axes[0].plot(train_loss_mean, label='Train Loss', linewidth=4, color='tab:green')
    axes[0].fill_between(np.arange(num_epochs), train_loss_mean - train_loss_std, train_loss_mean + train_loss_std,
                         color='tab:green', alpha=0.2)  
    axes[0].set_xlabel('Epoch', fontsize=25)
    axes[0].set_ylabel('Loss', fontsize=25)
    axes[0].set_title('Train Loss', fontsize=30)
    axes[0].legend(fontsize=25)
    axes[0].tick_params(axis='both', which='major', labelsize=25)
    axes[0].grid()

    # Plot Test Loss, QA Test Loss, and QA Prompt Loss in the second plot (axes[1])
    axes[1].plot(test_loss_mean, label='Test Loss', linewidth=4, color='tab:red') 
    axes[1].fill_between(np.arange(num_epochs), test_loss_mean - test_loss_std, test_loss_mean + test_loss_std,
                        color='tab:red', alpha=0.2)

    axes[1].plot(QA_test_loss_mean, label='QA Test Loss', linewidth=4, color='tab:blue') 
    axes[1].fill_between(np.arange(num_epochs), QA_test_loss_mean - QA_test_loss_std, QA_test_loss_mean + QA_test_loss_std,
                        color='tab:blue', alpha=0.2)

    axes[1].plot(QA_prompt_loss_mean, label='QA Prompt Loss', linewidth=4, color='tab:purple') 
    axes[1].fill_between(np.arange(num_epochs), QA_prompt_loss_mean - QA_prompt_loss_std, QA_prompt_loss_mean + QA_prompt_loss_std,
                        color='tab:purple', alpha=0.2)

    axes[1].set_xlabel('Epoch', fontsize=25)
    axes[1].set_ylabel('Loss', fontsize=25)
    axes[1].set_title('Test Losses', fontsize=30)
    axes[1].legend(fontsize=25)
    axes[1].tick_params(axis='both', which='major', labelsize=25)
    axes[1].grid()

    # Color map for different directions
    direction_color_maps = [plt.cm.Blues, plt.cm.Reds, plt.cm.Greens, plt.cm.Purples]

    # Plot Projections for (W_K a)^T (W_Q b)
    a_b_pairs = ['xf', 'b_k']  # We are interested in 'xf' and 'b_k' combinations
    for i, a in enumerate(a_b_pairs):
        for j, b in enumerate(a_b_pairs):
            direction_pair = f'{a}_KQ_{b}'  # Projection format
            # Access the projections for W_K and W_Q for the a, b pairs
            stats_K = recorded_matrices_mean['W_K'][direction_pair]
            stats_K_std = recorded_matrices_std['W_K'][direction_pair]

            # Plot stats for the (W_K a)^T (W_Q b) pair
            color_map = direction_color_maps[i + j]
            label = f'({a}_KQ_{b})'
            plot_stats(axes[2], stats_K, stats_K_std, direction_pair, color_map, ['o', 'o', 'o'], label)

    axes[2].legend(fontsize=25)
    axes[2].set_title("(W_K a)^T (W_Q b) Projections", fontsize=30)
    axes[2].tick_params(axis='both', which='major', labelsize=25)
    axes[2].grid()

    # Plot Projections for 'W_O' (b_k and xf directions)
    plot_stats(axes[3], recorded_matrices_mean['W_O']['b_k'], recorded_matrices_std['W_O']['b_k'], 'b_k', direction_color_maps[2], ['o', 'o', 'o'], 'b_k')
    plot_stats(axes[3], recorded_matrices_mean['W_O']['xf'], recorded_matrices_std['W_O']['xf'], 'xf', direction_color_maps[1], ['o', 'o', 'o'], 'xf')
    axes[3].legend(fontsize=25)
    axes[3].set_title("W_V Projections", fontsize=30)
    axes[3].tick_params(axis='both', which='major', labelsize=25)
    axes[3].grid()

    fig.tight_layout()

    create_dir_if_not_exists('Figures')
    filename = f'Figures/3loss_sigma_error_Kb_w2v_proj_u{u}_b{b_label}_noise{sigma_p}_d{d}_K{K}_J{J_tr}_L{L}_lr{learning_rate}_bs{batch_size}_ep{num_epochs}_gamma{gamma}_wd{weight_decay}_q{q}_qO{q_O}_s0{sigma_0}_s1{sigma_1}_M{M}_{OOD}_{repeat}.jpg'
    plt.savefig(filename)
    plt.show()

class Transformer(torch.nn.Module):
    def __init__(self, M, d_model, sigma_0, sigma_1, H, device):
        super(Transformer, self).__init__()
        self.M = M
        self.d_model = d_model
        self.H = H
        self.device = device
        # Initialize weights for multi-head attention
        self.W_O = torch.nn.Parameter(torch.randn(H, d_model, d_model) * sigma_1, requires_grad=True)
        self.W_K = torch.nn.Parameter(torch.randn(H, d_model, d_model) * sigma_0, requires_grad=True)
        self.W_Q = torch.nn.Parameter(torch.randn(H, d_model, d_model) * sigma_0, requires_grad=True)
        # self.W_K = torch.nn.Parameter(torch.eye(d_model).repeat(H, 1, 1) * sigma_0, requires_grad=True)
        # self.W_Q = torch.nn.Parameter(torch.eye(d_model).repeat(H, 1, 1) * sigma_0, requires_grad=True)

    def forward(self, X):
        batch_size, seq_len, _ = X.size()

        # Multi-head attention: duplicate input X across heads
        X_repeated = X.unsqueeze(1).expand(batch_size, self.H, seq_len, self.d_model) # Shape: batch_size x H x seq_len x d_model
        # Cross-attention
        KX = torch.einsum('hdd,bhid->bhid', self.W_K, X_repeated[:, :, :-1, :]) # Shape: batch_size x H x (seq_len) x d_model
        QX = torch.einsum('hdd,bhd->bhd', self.W_Q, X_repeated[:, :, -1, :]) # Shape: batch_size x H x d_model
        # # Compute attention scores
        attn_scores = torch.einsum('bhid,bhd->bhi', KX, QX) # Shape: batch_size x H x (seq_len)
        ############################################################
        # Apply softmax to get attention weights
        softmax_weights = torch.softmax(attn_scores, dim=-1) # Shape: batch_size x H x (seq_len) x (seq_len)
        # Attention output: weighted sum of the values
        head_outputs = torch.einsum('bhi,bhid->bhd', softmax_weights, X_repeated[:, :, :-1, :]) # Shape: batch_size x H x (seq_len) x d_model
        # X_hat_last = head_outputs
        X_hat_last = X_repeated[:, :, -1, :]
        # Final step: Weighted sum with W_O and normalization
        
        # X_hat_last = torch.sum(X[:, -self.M:, :], dim=-2)  # Shape: batch_size x H x d_model
        W_O_X_hat_last = torch.einsum('bhd,hde->bhe', head_outputs, self.W_O)  # Shape: batch_size x H x (seq_len-1) x d_model
        X_hat_last = torch.sum(X_hat_last, dim=1)
        W_O_X_hat_last = torch.sum(W_O_X_hat_last, dim=1)
        # Layer-wise L2 normalization and combine results
        h_hat_J_plus_1 = W_O_X_hat_last / torch.norm(W_O_X_hat_last, p=2, dim=-1, keepdim=True)  # Shape: batch_size x d_model
        h_J_plus_1 = (X_hat_last + h_hat_J_plus_1)  # Shape: batch_size x d_model
        #######################################################################################################################################
                
        return h_J_plus_1

def generate_dictionary_U(d, K, K_irre, u, b_label, u_irre):
    # U = torch.zeros(d, K + 1)
    U = torch.zeros(d, K * 2 + K_irre)
    for i in range(K):
        column = torch.zeros(d)
        column[i % d] = u
        U[:, i] = column
        label_vector = torch.zeros(d) # K concepts have (up to) K different low-level concepts
        label_vector[(i+K)%d] = u
        U[:, i+K] = label_vector 
    for i in range(K_irre):
        column_irre = torch.zeros(d)
        column_irre[(i+2*K) % d] = u_irre
        U[:, i+2*K] = column_irre
    # label_vector = torch.zeros(d) # K concepts have one shared concept
    # label_vector[K] = b_label
    # U[:, K] = label_vector
    return U  # (d, K+1)

def Dataset_w2v_yconcept(U, K, K_irre, b_label, x_a, J, M, d, n, batch_size, num_epochs, sigma_p, device): # Without a_k appearing in the sentence
    U = U.to(device)
    k = torch.randint(low=0, high=K, size=(n,), device=device)  # (n, )
    
    k_irre = torch.randint(low=0, high=K_irre, size=(n, (J+1)*(M-1)))
    prompt = torch.zeros(n, (J+1)*(M+1), d, device=device)  # (n, 2J+2, d)
    # idx = torch.randint(low=0, high=2, size=(J+1, n), device=device)  # (J+1, n)
    idx = torch.zeros(J+1, n, device=device)

    # Set the last row (J+1-th row), with the first half as 0 and the second half as 1
    idx[-1, :] = torch.arange(n, device=device) % 2
 
    # Determine the alternating start value for the first row based on the last row
    # If the first element of the last row is 0, the first row starts with 0; otherwise, it starts with 1
    start_value = idx[-1, 0].item()

    # Fill the first J rows with alternating 0s and 1s
    for i in range(J):
        idx[i, :] = (torch.arange(n, device=device) + start_value + i) % 2 # Alternate between 0 and 1 for each row

    e = 2 * idx - 1  # (J+1, n), converting to [-1, 1]

    b = (U[:, K+k].T)  # (n, d)
    irres = (U[:, 2*K+k_irre].permute(1, 2, 0)) # ((J+1)*(M-1), n, d)
    noise_irre = torch.randn(n, (J+1)*(M-1), d, device=device) * sigma_p
    noise = (torch.randn(n, d, device=device) * sigma_p)
    for j in range(J+1):
        prompt[:, ((M+1)*j+M-1), :] = e[j, :].unsqueeze(-1).repeat(1, d) * b * b_label + x_a*U[:, k].T# (n, d) element-wise product
        prompt[:, ((M+1)*j+M-1), :] += noise

        prompt[:, (M+1)*j+M, :] = e[j, :].unsqueeze(-1).repeat(1, d) * b * b_label + U[:, k].T + noise  # (n, d)

        prompt[:, ((M+1)*j):((M+1)*j+M-1), :] = irres[:, ((M-1)*j):((M-1)*j+M-1), :] + noise_irre[:, ((M-1)*j):((M-1)*j+M-1), :]
    
    idx_labels = idx[-1, :]  # (n,)
    idx_labels = idx_labels + (7*k + 3)
    return prompt, idx_labels, noise

def QA_Data_yconcept(U, K, K_irre, b_label, x_a, M, d, n, sigma_p, device): # M is document length
    U = U.to(device)
    k = torch.randint(low=0, high=K, size=(n,), device=device)
    QA = torch.zeros(n, M+3, d, device=device)
    idx = torch.arange(n, device=device) % 2
    e = 2 * idx - 1
    b = (U[:, K+k].T)  # (n, d)
    noise = (torch.randn(n, M+1, d, device=device) * sigma_p)
    label_vec = e.unsqueeze(-1).repeat(1, d) * b * b_label
    task_concept_vector = U[:, k].T
    QA[:, -1, :] = task_concept_vector + label_vec + noise[:, -1, :]# (n, d) element-wise product
    QA[:, -2, :] = x_a * task_concept_vector + label_vec + noise[:, -1, :]
    QA[:, -3, :] = task_concept_vector
    for j in range(M):
        QA[:, j, :] = U[:, 2*K+j].T + noise[:, j, :]
    idx_labels = idx + (7*k + 3)
    return QA, idx_labels, noise

def QA_prompt_yconcept(U, K, K_irre, b_label, x_a, J, M, d, n, sigma_p, device):
    U = U.to(device)
    k = torch.randint(low=0, high=K, size=(n,), device=device)  # (n, )
    k_irre = torch.randint(low=0, high=K_irre, size=(n, (J+1)*(M)))
    prompt = torch.zeros(n, (J+1)*(M+3), d, device=device)  # (n, 2J+2, d)
    # idx = torch.randint(low=0, high=2, size=(J+1, n), device=device)  # (J+1, n)
    idx = torch.zeros(J+1, n, device=device)

    # Set the last row (J+1-th row), with the first half as 0 and the second half as 1
    idx[-1, :] = torch.arange(n, device=device) % 2

    # Determine the alternating start value for the first row based on the last row
    # If the first element of the last row is 0, the first row starts with 0; otherwise, it starts with 1
    start_value = idx[-1, 0].item()

    # Fill the first J rows with alternating 0s and 1s
    for i in range(J):
        idx[i, :] = (torch.arange(n, device=device) + start_value + i) % 2 # Alternate between 0 and 1 for each row

    e = 2 * idx - 1  # (J+1, n), converting to [-1, 1]

    b = (U[:, K+k].T)  # (n, d)
    irres = (U[:, 2*K+k_irre].permute(1, 2, 0)) # ((J+1)*(M-2), n, d)
    noise_irre = torch.randn(n, (J+1)*(M), d, device=device) * sigma_p
    noise = (torch.randn(n, d, device=device) * sigma_p)
    for j in range(J+1):
        prompt[:, ((M+3)*j+M+1), :] = e[j, :].unsqueeze(-1).repeat(1, d) * b * b_label + x_a * U[:, k].T # (n, d) element-wise product
        prompt[:, ((M+3)*j+M+1), :] += noise

        prompt[:, (M+3)*j+M+2, :] = e[j, :].unsqueeze(-1).repeat(1, d) * b * b_label + U[:, k].T  # (n, d)
        prompt[:, (M+3)*j+M+2, :] += noise
        prompt[:, ((M+3)*j+M), :] = U[:, k].T
        prompt[:, ((M+3)*j):((M+3)*j+M), :] = irres[:, ((M)*j):((M)*j+M), :] + noise_irre[:, ((M)*j):((M)*j+M), :]
    
    idx_labels = idx[-1, :]  # (n,)
    idx_labels = idx_labels + (7*k + 3)
    return prompt, idx_labels, noise

def main():
    # Generate dictionary matrix U
    U = generate_dictionary_U(d, K, K_irre, u, b_label, u_irre).to(device)
    
    # Generate training dataset
    w, _, noise = QA_Data_yconcept(U, K, K_irre, b_label, x_a, M, d, n, sigma_p, device=device)
    dataset = TensorDataset(w)
    dataloader = DataLoader(dataset, batch_size=n, shuffle=False, drop_last=False)
    
    # Generate three types of test datasets
    w_test, idx_test_in_U_new, noise_test = Dataset_w2v_yconcept(U, K, K_irre, b_label, x_a, L, 1, d, n_test, batch_size, num_epochs, sigma_p, device=device)
    QA_test, idx_QA_test, noise_QA_test = QA_Data_yconcept(U, K, K_irre, b_label, x_a, M, d, n_test, sigma_p, device=device)
    QA_prompt_test, idx_QA_prompt_test, noise_QA_prompt_test = QA_prompt_yconcept(U, K, K_irre, b_label, x_a, J_tr, M, d, n_test, sigma_p, device=device)
    
    # Create DataLoaders for test datasets
    test_dataloader = DataLoader(TensorDataset(w_test), batch_size=n_test, shuffle=False, num_workers=0)
    QA_test_dataloader = DataLoader(TensorDataset(QA_test), batch_size=n_test, shuffle=False, num_workers=0)
    QA_prompt_dataloader = DataLoader(TensorDataset(QA_prompt_test), batch_size=n_test, shuffle=False, num_workers=0)
    
    # Initialize Transformer model
    model = Transformer(M, d, sigma_0, sigma_1, H, device).to(device)
    
    directions, U_new = record_directions_w2v_onehead_Kb_ycontaina(U, K, d, K_irre, x_a)
    U_new = U_new.to(device)
    
    recorded_matrices = {
        'W_K': {f'{a}_KQ_{b}': {'avg': [], 'min': [], 'max': []} for a in ['xf', 'b_k'] for b in ['xf', 'b_k']},
        'W_O': {dir: {'avg': [], 'min': [], 'max': []} for dir in directions.keys()}
    }
    
    gradient_matrices = {
        'W_K': {dir: {'avg': [], 'min': [], 'max': []} for dir in directions.keys()},
        'W_Q': {dir: {'avg': [], 'min': [], 'max': []} for dir in directions.keys()},
        'W_O': {dir: {'avg': [], 'min': [], 'max': []} for dir in directions.keys()}
    }
    
    gradient_info = {key: [] for key in gradient_matrices.keys()}
    current_epoch = 0
    
    optimizer = optim.SGD(model.parameters(), lr=learning_rate)
    
    training_losses = []
    ICL_zero_one_losses = []
    QA_zero_one_losses = []
    QA_ICL_zero_one_losses = []
    
    recorded_matrices, stats_per_matrix, gradient_info = record_memory_lengths_over_epochs_w2v_onehead_Kb_ycontaina(directions, model, recorded_matrices, gradient_info)
    
    for current_epoch in range(num_epochs):
        for batch in dataloader:
            inputs = batch[0].to(device)
            model.train()
            optimizer.zero_grad()
            model.attention_weights = []
            outputs = model(inputs[:, :-1, :])
            predictions = outputs
            target = inputs[:, -1, :]
            X_pred = torch.einsum('nd, nd->n', target, predictions)
            product_pred = torch.exp(U_new.T @ predictions.T)
            product_pred = torch.sum(product_pred, dim=0)
            log_product_pred = torch.log(product_pred)
            loss = log_product_pred - X_pred
            loss = loss.mean()
            loss.backward()
            
            with torch.no_grad():
                for param in model.parameters():
                    if param is model.W_K:
                        param.grad.data *= q
                    if param is model.W_Q:
                        param.grad.data *= q
                    if param is model.W_O:
                        param.grad.data *= q_O
            
            optimizer.step()
            
            recorded_matrices, stats_per_matrix, gradient_info = record_memory_lengths_over_epochs_w2v_onehead_Kb_ycontaina(directions, model, recorded_matrices, gradient_info)
            training_loss = loss.item() / len(dataloader)
            training_losses.append(training_loss)
            
            model.eval()
            
            # Evaluate on test_dataloader
            with torch.no_grad():
                for batch in test_dataloader:
                    inputs = batch[0]
                    outputs = model(inputs[:, :-1, :])
                    log_probs = torch.matmul(outputs, U_new)
                    current_idx = torch.argmax(log_probs, dim=-1)
                    ICL_zero_one_accuracy = (idx_test_in_U_new == current_idx).sum().item() / n_test
                ICL_zero_one_losses.append(1 - ICL_zero_one_accuracy)
                
                # Evaluate on QA_test_dataloader
                for batch in QA_test_dataloader:
                    inputs = batch[0]
                    outputs = model(inputs[:, :-1, :])
                    log_probs = torch.matmul(outputs, U_new)
                    current_idx = torch.argmax(log_probs, dim=-1)
                    QA_zero_one_accuracy = (idx_QA_test == current_idx).sum().item() / n_test
                QA_zero_one_losses.append(1 - QA_zero_one_accuracy)
                
                # Evaluate on QA_prompt_dataloader
                for batch in QA_prompt_dataloader:
                    inputs = batch[0]
                    outputs = model(inputs[:, :-1, :])
                    log_probs = torch.matmul(outputs, U_new)
                    current_idx = torch.argmax(log_probs, dim=-1)
                    QA_ICL_zero_one_accuracy = (idx_QA_prompt_test == current_idx).sum().item() / n_test
                QA_ICL_zero_one_losses.append(1 - QA_ICL_zero_one_accuracy)
            
            print_epoch_stats_w2v_onehead_Kb_ycontaina(current_epoch, stats_per_matrix, num_epochs, training_loss, ICL_zero_one_accuracy, QA_zero_one_accuracy, QA_ICL_zero_one_accuracy, gradient_info)
    
    return training_losses, ICL_zero_one_losses, QA_zero_one_losses, QA_ICL_zero_one_losses, recorded_matrices

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    CUDA_LAUNCH_BLOCKING=1
    H = 1
    u = 1
    x_a = 0.1
    u_irre = 1
    b_label = 1
    M = 30
    L = 5
    K = 2
    K_irre = 100
    J_tr = 4
    d = 3000
    gamma = 2*1e7
    weight_decay = 2*1e-6
    m = 1
    n_test = 200
    sigma_0 = 1e-3
    sigma_1 = 5*1e-3
    sigma_p = 1e-2
    batch_size = 4
    learning_rate = 5*1e1
    num_epochs = 2000
    n = 200
    OOD = 'ID'
    partition_OOD2 = 0.8
    repeat = 10
    q = 1
    q_O = 1e-5
    
    train_loss_all = np.zeros((repeat, num_epochs))
    test_loss_all = np.zeros((repeat, num_epochs))
    QA_test_loss_all = np.zeros((repeat, num_epochs))
    QA_prompt_loss_all = np.zeros((repeat, num_epochs))
    
    U = generate_dictionary_U(d, K, K_irre, u, b_label, u_irre).to(device)
    directions, U_new = record_directions_w2v_onehead_Kb_ycontaina(U, K, d, K_irre, x_a)
    matrix_shape = (len(directions.keys()), 3)
    
    recorded_matrices_all = []
    
    for rep in range(repeat):    
        training_losses, ICL_zero_one_losses, QA_zero_one_losses, QA_ICL_zero_one_losses, recorded_matrices = main()
        train_loss_all[rep, :] = training_losses
        test_loss_all[rep, :] = ICL_zero_one_losses
        QA_test_loss_all[rep, :] = QA_zero_one_losses
        QA_prompt_loss_all[rep, :] = QA_ICL_zero_one_losses
        recorded_matrices_all.append(recorded_matrices)
    
    train_loss_mean = np.mean(train_loss_all, axis=0)
    train_loss_std = np.std(train_loss_all, axis=0)
    test_loss_mean = np.mean(test_loss_all, axis=0)
    test_loss_std = np.std(test_loss_all, axis=0)
    QA_test_loss_mean = np.mean(QA_test_loss_all, axis=0)
    QA_test_loss_std = np.std(QA_test_loss_all, axis=0)
    QA_prompt_loss_mean = np.mean(QA_prompt_loss_all, axis=0)
    QA_prompt_loss_std = np.std(QA_prompt_loss_all, axis=0)
    
    recorded_matrices_mean = {
        'W_K': {f'{a}_KQ_{b}': {'avg': [], 'min': [], 'max': []} for a in ['xf', 'b_k'] for b in ['xf', 'b_k']},
        'W_O': {dir: {'avg': [], 'min': [], 'max': []} for dir in directions.keys()}
    }
    recorded_matrices_std = {
        'W_K': {f'{a}_KQ_{b}': {'avg': [], 'min': [], 'max': []} for a in ['xf', 'b_k'] for b in ['xf', 'b_k']},
        'W_O': {dir: {'avg': [], 'min': [], 'max': []} for dir in directions.keys()}
    }
    
    for key in recorded_matrices_mean.keys():
        if key == 'W_O':
            for dir_key in directions.keys():
                avg_values = [recorded_matrices_all[re][key][dir_key]['avg'] for re in range(repeat)]
                min_values = [recorded_matrices_all[re][key][dir_key]['min'] for re in range(repeat)]
                max_values = [recorded_matrices_all[re][key][dir_key]['max'] for re in range(repeat)]
                
                recorded_matrices_mean[key][dir_key]['avg'] = np.mean(avg_values, axis=0)
                recorded_matrices_mean[key][dir_key]['min'] = np.mean(min_values, axis=0)
                recorded_matrices_mean[key][dir_key]['max'] = np.mean(max_values, axis=0)
                
                recorded_matrices_std[key][dir_key]['avg'] = np.std(avg_values, axis=0)
                recorded_matrices_std[key][dir_key]['min'] = np.std(min_values, axis=0)
                recorded_matrices_std[key][dir_key]['max'] = np.std(max_values, axis=0)
        elif key == 'W_K':
            proj_lengths = {f'{a}_KQ_{b}': [] for a in ['xf', 'b_k'] for b in ['xf', 'b_k']}
            for dir_pair in proj_lengths.keys():
                avg_values = [recorded_matrices_all[re][key][dir_pair]['avg'] for re in range(repeat)]
                min_values = [recorded_matrices_all[re][key][dir_pair]['min'] for re in range(repeat)]
                max_values = [recorded_matrices_all[re][key][dir_pair]['max'] for re in range(repeat)]
                
                recorded_matrices_mean[key][dir_pair]['avg'] = np.mean(avg_values, axis=0)
                recorded_matrices_mean[key][dir_pair]['min'] = np.mean(min_values, axis=0)
                recorded_matrices_mean[key][dir_pair]['max'] = np.mean(max_values, axis=0)
                
                recorded_matrices_std[key][dir_pair]['avg'] = np.std(avg_values, axis=0)
                recorded_matrices_std[key][dir_pair]['min'] = np.std(min_values, axis=0)
                recorded_matrices_std[key][dir_pair]['max'] = np.std(max_values, axis=0)
    
    plot_one_sigmaerr_loss_coefficients_dynamics_ycontaina(train_loss_mean, train_loss_std, test_loss_mean, test_loss_std, QA_test_loss_mean, QA_test_loss_std, QA_prompt_loss_mean, QA_prompt_loss_std, recorded_matrices_mean, recorded_matrices_std, u, b_label, sigma_p, d, K, J_tr, L, learning_rate, batch_size, num_epochs, gamma, weight_decay, OOD, repeat, q, q_O, sigma_0, sigma_1, M)