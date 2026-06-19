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
from Demo_Functions import record_memory_lengths_over_epochs_w2v_onehead_Kb_ycontaina, print_epoch_stats_w2v_onehead_Kb_ycontaina, record_directions_w2v_onehead_Kb_ycontaina, plot_one_sigmaerr_loss_coefficients_dynamics_ycontaina
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42
matplotlib.rcParams['font.size'] = 16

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

        # # Initialize both W_K and W_Q with the same Gaussian distribution
        # initial_value = torch.randn(H, d_model, d_model) * sigma_0
        # # # Define the parameters as nn.Parameters, ensuring they evolve independently
        # self.W_K = torch.nn.Parameter(initial_value.clone(), requires_grad=True)
        # self.W_Q = torch.nn.Parameter(initial_value.clone(), requires_grad=True)

    def forward(self, X):
        batch_size, seq_len, _ = X.size()

        # Multi-head attention: duplicate input X across heads
        X_repeated = X.unsqueeze(1).expand(batch_size, self.H, seq_len, self.d_model) # Shape: batch_size x H x seq_len x d_model

        # # Self-attention
        # #######################################################################################################################################
        # KX = torch.einsum('bhid,hde->bhie', X_repeated[:, :, :, :], self.W_K) # Shape: batch_size x H x (seq_len) x d_model
        # QX = torch.einsum('bhld,hde->bhle', X_repeated[:, :, :, :], self.W_Q) # Shape: batch_size x H x (seq_len) x d_model
        # # # Compute attention scores
        # attn_scores = torch.einsum('bhid,bhdl->bhil', KX, QX.permute(0,1,3,2)) # Shape: batch_size x H x (seq_len)
        # ############################################################
        # # Apply softmax to get attention weights
        # softmax_weights = torch.softmax(attn_scores, dim=-1) # Shape: batch_size x H x (seq_len) x (seq_len)
        # # Attention output: weighted sum of the values
        # head_outputs = torch.einsum('bhil,bhld->bhld', softmax_weights, X_repeated[:, :, :, :]) # Shape: batch_size x H x (seq_len) x d_model
        # X_hat_last = head_outputs[:, :, -1, :]  # Shape: batch_size x H x d_model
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
    QA = torch.zeros(n, M+2, d, device=device)
    idx = torch.arange(n, device=device) % 2
    e = 2 * idx - 1
    b = (U[:, K+k].T)  # (n, d)
    noise = (torch.randn(n, M+1, d, device=device) * sigma_p)
    label_vec = e.unsqueeze(-1).repeat(1, d) * b * b_label
    task_concept_vector = U[:, k].T
    QA[:, -1, :] = task_concept_vector + label_vec + noise[:, -1, :]# (n, d) element-wise product
    QA[:, -2, :] = x_a * task_concept_vector + label_vec + noise[:, -1, :]
    QA[:, -3, :] = task_concept_vector + noise[:, M-1, :]
    for j in range(M-1):
        QA[:, j, :] = U[:, 2*K+j].T + noise[:, j, :]
    return QA, idx, noise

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
    
    # Generate prompt w
    w, _, noise = QA_Data_yconcept(U, K, K_irre, b_label, x_a, M, d, n, sigma_p, device=device)
    # w, _, noise = QA_prompt_yconcept(U, K, K_irre, b_label, x_a, L, M, d, n, sigma_p, device=device)
    # w, _, noise = Dataset_w2v_yconcept(U, K, K_irre, b_label, x_a, L, 1, d, n, batch_size, num_epochs, sigma_p, device=device)
    # Convert documents to training dataset
    dataset = TensorDataset(w)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, drop_last=False)
        
    # Create test dataset
    w_test, idx_test_in_U_new, noise_test = Dataset_w2v_yconcept(U, K, K_irre, b_label, x_a, L, 1, d, n_test, batch_size, num_epochs, sigma_p, device=device)
    test_dataset = TensorDataset(w_test)
    test_dataloader = DataLoader(test_dataset, batch_size=n_test, shuffle=False, num_workers=0)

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
    # Initialize dictionary to store gradients over epochs
    gradient_info = {key: [] for key in gradient_matrices.keys()}
    current_epoch = 0
    learning_rate = 2/ (weight_decay * (current_epoch + gamma))
    # Define loss function and optimizer
    optimizer = optim.SGD(model.parameters(), lr=learning_rate)

    # Train Transformer model
    
    training_losses = []
    ICL_zero_one_losses = []
    reconstruction_losses = []
    attention_maps = []
    recorded_matrices, stats_per_matrix, gradient_info = record_memory_lengths_over_epochs_w2v_onehead_Kb_ycontaina(directions, model, recorded_matrices, gradient_info)
    # Training loop
    for batch in dataloader:
        current_epoch += 1

        lr_decay = 2/ (weight_decay * (current_epoch + gamma))

        # Setting the decaying learning rate
        # if current_epoch <= T1:
        #     lr_decay = 2/ (weight_decay * (current_epoch + gamma))
        # else:
        #     lr_decay = 2/ (weight_decay * (current_epoch -T1 + gamma))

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

        # l2 loss
        # loss = (target - predictions)**2

        # Cross-entropy        
        X_pred = torch.einsum('nd, nd->n', target, predictions)
        product_pred = torch.exp(U_new.T @ predictions.T)
        product_pred = torch.sum(product_pred, dim=0)
        log_product_pred = torch.log(product_pred)
        loss = log_product_pred - X_pred

        loss = loss.mean()
        # Regularizing the loss
        loss += 0.5 * weight_decay * (model.W_O.norm() ** 2 + model.W_Q.norm() ** 2 + model.W_K.norm() ** 2) # 
        
        # Backward pass
        loss.backward()

        # # Normalize gradients
        # for param in model.parameters():
        #     if param.grad is not None:
        #         param.grad.data = param.grad.data / (param.grad.data.norm())

        # Optimization step

        # Update the parameters with different learning rates
        with torch.no_grad():
            for param in model.parameters():
                # if param is model.W_K:
                #     param.grad.data *= q # 1/(torch.norm(param.grad.data).item())
                # if param is model.W_Q:
                #     param.grad.data  *= q # 1/(torch.norm(param.grad.data).item())
                if param is model.W_K:
                    param.grad.data *= 1/(torch.norm(param.grad.data).item()) # q 
                if param is model.W_Q:
                    param.grad.data  *= 1/(torch.norm(param.grad.data).item()) # q 
                if param is model.W_O:
                    param.grad.data *= q_O # 1/(torch.norm(param.grad.data).item()) * q

            # Two stage
                # if current_epoch <= T1:
                #     if param is model.W_K:
                #         param.grad.data *= 0
                #     if param is model.W_Q:
                #         param.grad.data *= 0
                #     if param is model.W_O:
                #         param.grad.data *= q_O # 1/(torch.norm(param.grad.data).item()) * 
                # else:
                #     if param is model.W_O:
                #         param.grad.data  *= 0
                #     if param is model.W_K:
                #         param.grad.data *= q # 1/(torch.norm(param.grad.data).item())
                #     if param is model.W_Q:
                #         param.grad.data  *= q # 1/(torch.norm(param.grad.data).item())


        optimizer.step()

        recorded_matrices, stats_per_matrix, gradient_info = record_memory_lengths_over_epochs_w2v_onehead_Kb_ycontaina(directions, model, recorded_matrices, gradient_info)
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
        
        print_epoch_stats_w2v_onehead_Kb_ycontaina(current_epoch, stats_per_matrix, num_epochs, training_loss, ICL_zero_one_accuracy, gradient_info)
        
    learning_rate = lr_decay
    return training_losses, ICL_zero_one_losses, recorded_matrices

if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    CUDA_LAUNCH_BLOCKING=1
    H = 1
    u = 1
    x_a = 0.1
    u_irre = 1
    b_label = 1
    M = 20
    L = 5  # Number of tokens in demonstration for In-Context Learning Tasks
    K = 2  # Number of topics (second-layer non-terminal symbols)
    K_irre = 100
    J_tr = 4
    d = 3000 # Reparameterization dimension of data
    gamma = 2*1e7
    weight_decay = 2*1e-6
    m = 1 # Certain dimension
    n_test = 200 # Number of test times to check whether the model can generate plausible content, associating correct memory
    sigma_0 = 1e-3
    sigma_1 = 5*1e-4
    sigma_p = 1e-4
    batch_size = 4
    learning_rate = 1e-5
    # T1 = 100
    num_epochs = 200
    n = num_epochs * batch_size  # Number of documents to generate
    # OOD Type
    OOD = 'ID' # 'ID'; 'OOD1'; 'OOD2'; 'OOD3'
    partition_OOD2 = 0.8
    repeat = 10
    q = 1
    q_O = 1e-3
    train_loss_all = np.zeros((repeat,num_epochs))
    test_loss_all = np.zeros((repeat,num_epochs))
    U = generate_dictionary_U(d, K, K_irre, u, b_label, u_irre).to(device)
    directions, U_new = record_directions_w2v_onehead_Kb_ycontaina(U, K, d, K_irre, x_a)
    matrix_shape = (len(directions.keys()), 3) 

    recorded_matrices_all = []

    for rep in range(repeat):    
        training_losses, ICL_zero_one_losses, recorded_matrices = main()
        train_loss_all[rep, :] = training_losses
        test_loss_all[rep, :] = ICL_zero_one_losses
        recorded_matrices_all.append(recorded_matrices)
    train_loss_mean = np.mean(train_loss_all, axis=0)
    train_loss_std = np.std(train_loss_all, axis=0)
    test_loss_mean = np.mean(test_loss_all, axis=0)
    test_loss_std = np.std(test_loss_all, axis=0)
    # Initialize recorded_matrices_mean and recorded_matrices_std with the same structure as recorded_matrices
    recorded_matrices_mean = {
        'W_K': {f'{a}_KQ_{b}': {'avg': [], 'min': [], 'max': []} for a in ['xf', 'b_k'] for b in ['xf', 'b_k']},
        'W_O': {dir: {'avg': [], 'min': [], 'max': []} for dir in directions.keys()}
    }
    recorded_matrices_std = {
        'W_K': {f'{a}_KQ_{b}': {'avg': [], 'min': [], 'max': []} for a in ['xf', 'b_k'] for b in ['xf', 'b_k']},
        'W_O': {dir: {'avg': [], 'min': [], 'max': []} for dir in directions.keys()}
    }
    # Calculate mean and standard deviation while keeping the structure
    for key in recorded_matrices_mean.keys():
        if key == 'W_O':
            for dir_key in directions.keys():
                avg_values = [recorded_matrices_all[re][key][dir_key]['avg'] for re in range(repeat)]
                min_values = [recorded_matrices_all[re][key][dir_key]['min'] for re in range(repeat)]
                max_values = [recorded_matrices_all[re][key][dir_key]['max'] for re in range(repeat)]

                # Calculate mean across the repeat axis (axis=0)
                recorded_matrices_mean[key][dir_key]['avg'] = np.mean(avg_values, axis=0)
                recorded_matrices_mean[key][dir_key]['min'] = np.mean(min_values, axis=0)
                recorded_matrices_mean[key][dir_key]['max'] = np.mean(max_values, axis=0)

                # Calculate std across the repeat axis (axis=0)
                recorded_matrices_std[key][dir_key]['avg'] = np.std(avg_values, axis=0)
                recorded_matrices_std[key][dir_key]['min'] = np.std(min_values, axis=0)
                recorded_matrices_std[key][dir_key]['max'] = np.std(max_values, axis=0)
        elif key == 'W_K':
            proj_lengths = {f'{a}_KQ_{b}': [] for a in ['xf', 'b_k'] for b in ['xf', 'b_k']}
            for dir_pair in proj_lengths.keys():
                avg_values = [recorded_matrices_all[re][key][dir_pair]['avg'] for re in range(repeat)]
                min_values = [recorded_matrices_all[re][key][dir_pair]['min'] for re in range(repeat)]
                max_values = [recorded_matrices_all[re][key][dir_pair]['max'] for re in range(repeat)]

                # Calculate mean across the repeat axis (axis=0)
                recorded_matrices_mean[key][dir_pair]['avg'] = np.mean(avg_values, axis=0)
                recorded_matrices_mean[key][dir_pair]['min'] = np.mean(min_values, axis=0)
                recorded_matrices_mean[key][dir_pair]['max'] = np.mean(max_values, axis=0)

                # Calculate std across the repeat axis (axis=0)
                recorded_matrices_std[key][dir_pair]['avg'] = np.std(avg_values, axis=0)
                recorded_matrices_std[key][dir_pair]['min'] = np.std(min_values, axis=0)
                recorded_matrices_std[key][dir_pair]['max'] = np.std(max_values, axis=0)
    plot_one_sigmaerr_loss_coefficients_dynamics_ycontaina(train_loss_mean, train_loss_std, test_loss_mean, test_loss_std, recorded_matrices_mean, recorded_matrices_std, u, b_label, sigma_p, d, K, J_tr, L, learning_rate, batch_size, num_epochs, gamma, weight_decay, OOD, repeat, q, q_O, sigma_0, sigma_1, M)
    
