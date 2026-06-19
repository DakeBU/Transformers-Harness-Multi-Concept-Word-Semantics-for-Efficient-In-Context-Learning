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
# from scipy.ndimage import zoom
from matplotlib.ticker import ScalarFormatter, LogFormatterExponent
matplotlib.rcParams['pdf.fonttype'] = 42
matplotlib.rcParams['ps.fonttype'] = 42
matplotlib.rcParams['font.size'] = 16

# Function to create directory if it doesn't exist
def create_dir_if_not_exists(directory):
    if not os.path.exists(directory):
        os.makedirs(directory)

# Code for GPT
############################################################

def record_directions(U, K):
    directions = {
        'a_plus': [],
        'a_minus': [],
        'xf': [],
        'xr': []
    }

    for k in range(K):
        a_plus_k = (U[:, 4*k] + U[:, 4*k+1]) / 2
        a_minus_k = (U[:, 4*k+2] + U[:, 4*k+3]) / 2
        xf_k = (a_plus_k + a_minus_k) / 2
        xr_k = (a_plus_k - a_minus_k) / 2

        a_plus_k = a_plus_k / torch.norm(a_plus_k, p=2)
        a_minus_k = a_minus_k / torch.norm(a_minus_k, p=2)
        xf_k = xf_k / torch.norm(xf_k, p=2)
        xr_k = xr_k / torch.norm(xr_k, p=2)

        directions['a_plus'].append(a_plus_k)
        directions['a_minus'].append(a_minus_k)
        directions['xf'].append(xf_k)
        directions['xr'].append(xr_k)

    return directions

def record_memory_lengths_over_epochs(directions, model, recorded_matrices, gradient_info, cosine_values):
    # Initialize memory_lengths for each matrix
    memory_lengths = {
        'W_O_0': [], 'W_K_0': [], 'W_Q_0': [],
        'W_O_1': [], 'W_K_1': [], 'W_Q_1': []
    }

    # Initialize cosine values dictionary if empty (once per run)
    if not cosine_values:
        cosine_values = {
            'W_O_0': {'cosine': []}, 'W_K_0': {'cosine': []}, 'W_Q_0': {'cosine': []},
            'W_O_1': {'cosine': []}, 'W_K_1': {'cosine': []}, 'W_Q_1': {'cosine': []}
        }

    # Initialize stats_per_matrix for each direction
    stats_per_matrix = {
        key: {direction: {'avg': 0, 'min': float('inf'), 'max': float('-inf')}
              for direction in directions.keys()}
        for key in memory_lengths.keys()
    }

    # Loop over model parameters to compute projections for each matrix
    for name, W_matrix in model.named_parameters():
        if "W_O" in name or "W_K" in name or "W_Q" in name:
            key = name.split('.')[0]  # Get the key, e.g., W_O_0

            # Store projection lengths for each direction
            proj_lengths = {direction: [] for direction in directions.keys()}
            cosine_values_matrix = []  # Store cosine similarities for all k in the current epoch

            # Loop over each direction and compute projection lengths and cosine similarities
            for k in range(len(directions['a_plus'])):
                # Compute projection lengths for all directions
                for direction in directions.keys():
                    projection = torch.matmul(W_matrix, directions[direction][k])
                    proj_length = torch.norm(projection, p=2).item()
                    proj_lengths[direction].append(proj_length)

                # Compute cosine similarity between xf and xr
                projection_xf = torch.matmul(W_matrix, directions['xf'][k])
                projection_xr = torch.matmul(W_matrix, directions['xr'][k])
                cosine_sim = torch.nn.functional.cosine_similarity(projection_xf, projection_xr, dim=1).item()
                cosine_values_matrix.append(cosine_sim)

            # Store cosine similarity stats for the current epoch
            cosine_values[key]['cosine'].append({
                'avg': np.mean(cosine_values_matrix),
                'min': np.min(cosine_values_matrix),
                'max': np.max(cosine_values_matrix)
            })

            # Store average, min, max projection lengths for each direction
            for direction in directions.keys():
                avg_proj_length = np.mean(proj_lengths[direction])
                min_proj_length = np.min(proj_lengths[direction])
                max_proj_length = np.max(proj_lengths[direction])
                stats_per_matrix[key][direction]['avg'] = avg_proj_length
                stats_per_matrix[key][direction]['min'] = min_proj_length
                stats_per_matrix[key][direction]['max'] = max_proj_length

            # Append projection lengths for all directions in this epoch to memory_lengths[key]
            # Make sure all four directions are recorded
            memory_lengths[key].append([proj_lengths['a_plus'], proj_lengths['a_minus'], proj_lengths['xf'], proj_lengths['xr']])

    # Record gradient norms for each parameter
    for name, param in zip(memory_lengths.keys(), model.parameters()):
        if param.grad is not None:
            param_norm = param.grad.norm(2).item()
            gradient_info[name].append(param_norm)

    # Update recorded matrices with current memory lengths
    for key in recorded_matrices:
        recorded_matrices[key].append(memory_lengths[key])

    return recorded_matrices, stats_per_matrix, gradient_info, cosine_values

def print_epoch_stats(current_epoch, num_epochs, training_loss, stats_per_matrix, gradient_info, cosine_values):
    print(f"Epoch [{current_epoch}/{num_epochs}], Training Loss: {training_loss:.4f}")
    
    for matrix, directions in stats_per_matrix.items():
        print(f"Matrix: {matrix}")
        for direction, stats in directions.items():
            print(f"  Direction: {direction}")
            print(f"    Avg projection length: {stats['avg']:.4f}")
            print(f"    Min projection length: {stats['min']:.4f}")
            print(f"    Max projection length: {stats['max']:.4f}")
    
    # Print Gradient Norms
    print("\nGradient Norms:")
    for matrix, gradient_norms in gradient_info.items():
        print(f"  {matrix}: {gradient_norms[-1]:.4f}")
    
    # Print Cosine Similarity Values (Only one set of values)
    print("\nCosine Similarity Values:")
    for matrix, cosines in cosine_values.items():
        cosine_stats = cosines['cosine'][-1]
        print(f"  {matrix}: Avg Cosine: {cosine_stats['avg']:.4f}, Min Cosine: {cosine_stats['min']:.4f}, Max Cosine: {cosine_stats['max']:.4f}")

def plot_projection_evolution(memory_lengths_over_epochs, u, K, T, O, d, H_0, H_1, sigma_0, sigma_1, num_epochs):
    def plot_matrix_projection(ax, data, color_maps, marker_style, labels):
        for epoch in range(num_epochs):
            k_indices = np.arange(1, K + 1)

            for direction_idx, color_map in enumerate(color_maps):
                # We assume the data structure is [epoch][matrix][direction]
                for i in range(len(data[epoch])):  # Loop over matrices
                    proj_lengths = data[epoch][i][direction_idx]  # Extract lengths for each direction

                    if len(proj_lengths) == 0:  # If empty, skip this direction
                        continue

                    # Plot the projection lengths
                    ax.scatter(k_indices, proj_lengths, color=color_map(epoch / num_epochs), alpha=0.7, marker=marker_style[i])

        ax.set_xlabel('k (k ∈ [K])')
        ax.set_ylabel('Projection Length')
        ax.set_xticks(k_indices)
        ax.set_xlim(0.5, K + 0.5)
        ax.grid(True)

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Color maps correspond to four directions: a_plus, a_minus, x_f, x_r
    direction_color_maps = [plt.cm.Blues, plt.cm.Reds, plt.cm.Greens, plt.cm.Purples]

    # Plot W_K_0 and W_Q_0 on the same subplot with different markers
    plot_matrix_projection(axes[0, 0], memory_lengths_over_epochs['W_K_0'], direction_color_maps, ['o', 's'], ['W_K_0', 'W_Q_0'])
    plot_matrix_projection(axes[0, 0], memory_lengths_over_epochs['W_Q_0'], direction_color_maps, ['o', 's'], ['W_K_0', 'W_Q_0'])
    axes[0, 1].set_title("W_K_0 / W_Q_0")  # Unified title
    axes[0, 1].legend(handles=[
        plt.Line2D([0], [0], marker='o', color='w', label='W_K_0', markerfacecolor='black', markersize=8),
        plt.Line2D([0], [0], marker='s', color='w', label='W_Q_0', markerfacecolor='black', markersize=8)
    ])

    # Plot W_K_1 and W_Q_1 on the same subplot with different markers
    plot_matrix_projection(axes[0, 1], memory_lengths_over_epochs['W_K_1'], direction_color_maps, ['o', 's'], ['W_K_1', 'W_Q_1'])
    plot_matrix_projection(axes[0, 1], memory_lengths_over_epochs['W_Q_1'], direction_color_maps, ['o', 's'], ['W_K_1', 'W_Q_1'])
    axes[0, 0].set_title("W_K_1 / W_Q_1")  # Unified title
    axes[0, 0].legend(handles=[
        plt.Line2D([0], [0], marker='o', color='w', label='W_K_1', markerfacecolor='black', markersize=8),
        plt.Line2D([0], [0], marker='s', color='w', label='W_Q_1', markerfacecolor='black', markersize=8)
    ])

    # Plot W_O_0 in a separate subplot
    plot_matrix_projection(axes[1, 0], memory_lengths_over_epochs['W_O_0'], direction_color_maps, ['o'], ['W_O_0'])
    axes[1, 0].set_title("W_O_0")
    axes[1, 0].legend(handles=[
        plt.Line2D([0], [0], marker='o', color='w', label='W_O_0', markerfacecolor='black', markersize=8)
    ])

    # Plot W_O_1 in a separate subplot
    plot_matrix_projection(axes[1, 1], memory_lengths_over_epochs['W_O_1'], direction_color_maps, ['o'], ['W_O_1'])
    axes[1, 1].set_title("W_O_1")
    axes[1, 1].legend(handles=[
        plt.Line2D([0], [0], marker='o', color='w', label='W_O_1', markerfacecolor='black', markersize=8)
    ])

    # Color bar setup
    def add_color_bar(fig, cmap, label, cax):
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=0, vmax=num_epochs))
        cbar = fig.colorbar(sm, cax=cax)
        cbar.set_label(label, rotation=270, labelpad=2)
        cbar.ax.set_yticks([0, num_epochs])
        cbar.ax.set_yticklabels([0, num_epochs])

    # Add color bars for each direction
    cbar_ax1 = fig.add_axes([0.92, 0.75, 0.02, 0.2])
    add_color_bar(fig, plt.cm.Blues, 'Epoch (a_plus)', cbar_ax1)

    cbar_ax2 = fig.add_axes([0.92, 0.5, 0.02, 0.2])
    add_color_bar(fig, plt.cm.Reds, 'Epoch (a_minus)', cbar_ax2)

    cbar_ax3 = fig.add_axes([0.86, 0.75, 0.02, 0.2])
    add_color_bar(fig, plt.cm.Greens, 'Epoch (x_f)', cbar_ax3)

    cbar_ax4 = fig.add_axes([0.86, 0.5, 0.02, 0.2])
    add_color_bar(fig, plt.cm.Purples, 'Epoch (x_r)', cbar_ax4)

    plt.tight_layout(rect=[0, 0, 0.85, 1])

    create_dir_if_not_exists('Figures')
    filename = f'Figures/projection_evolution_u{u}_K{K}_T{T}_O{O}_d{d}_H0{H_0}_H1{H_1}_sigma0{sigma_0}_sigma1{sigma_1}_epochs{num_epochs}.png'
    plt.savefig(filename)
    plt.show()

def plot_projection_statistics(memory_lengths_over_epochs, u, K, T, O, d, H_0, H_1, sigma_0, sigma_1, num_epochs):
    def plot_stats(ax, data, color_maps, marker_style, label):
        epochs = np.arange(1, num_epochs + 1)

        for direction_idx, color_map in enumerate(color_maps):
            avg_values = []
            min_values = []
            max_values = []

            for epoch in range(num_epochs):
                # Extract the projection lengths for each epoch and each direction
                proj_lengths = np.array([data[epoch][i][direction_idx] for i in range(len(data[epoch]))])

                # Skip if proj_lengths is empty to avoid errors in min/max/mean calculations
                if proj_lengths.size == 0:
                    continue
                
                # Only calculate avg, min, and max if proj_lengths is non-empty
                avg_values.append(np.mean(proj_lengths, axis=0))
                min_values.append(np.min(proj_lengths, axis=0))
                max_values.append(np.max(proj_lengths, axis=0))

            # Ensure there is valid data before plotting
            if avg_values:
                avg_values = np.array(avg_values).mean(axis=1)
                min_values = np.array(min_values).min(axis=1)
                max_values = np.array(max_values).max(axis=1)

                ax.plot(epochs, avg_values, color=color_map(0.6), linestyle='-', label=f'{label} Avg', marker=marker_style[0])
                ax.plot(epochs, min_values, color=color_map(0.6), linestyle='--', label=f'{label} Min', marker=marker_style[1])
                ax.plot(epochs, max_values, color=color_map(0.6), linestyle='-.', label=f'{label} Max', marker=marker_style[2])

        ax.set_xlabel('Epoch')
        ax.set_ylabel('Projection Length')

    fig, axes = plt.subplots(2, 2, figsize=(18, 14))
    
    # Color maps correspond to four directions: a_plus, a_minus, x_f, x_r
    direction_color_maps = [plt.cm.Blues, plt.cm.Reds, plt.cm.Greens, plt.cm.Purples]

    # Plot W_K_0 and W_Q_0 statistics on the same subplot
    plot_stats(axes[0, 0], memory_lengths_over_epochs['W_K_0'], direction_color_maps, ['o', 'o', 'o'], 'W_K_0')
    plot_stats(axes[0, 0], memory_lengths_over_epochs['W_Q_0'], direction_color_maps, ['s', 's', 's'], 'W_Q_0')
    axes[0, 0].set_title("W_K_0 / W_Q_0 Statistics")
    axes[0, 0].legend(handles=[
        plt.Line2D([0], [0], marker='o', color='w', label='W_K_0', markerfacecolor='black', markersize=8),
        plt.Line2D([0], [0], marker='s', color='w', label='W_Q_0', markerfacecolor='black', markersize=8)
    ])

    # Plot W_K_1 and W_Q_1 statistics on the same subplot
    plot_stats(axes[0, 1], memory_lengths_over_epochs['W_K_1'], direction_color_maps, ['o', 'o', 'o'], 'W_K_1')
    plot_stats(axes[0, 1], memory_lengths_over_epochs['W_Q_1'], direction_color_maps, ['s', 's', 's'], 'W_Q_1')
    axes[0, 1].set_title("W_K_1 / W_Q_1 Statistics")
    axes[0, 1].legend(handles=[
        plt.Line2D([0], [0], marker='o', color='w', label='W_K_1', markerfacecolor='black', markersize=8),
        plt.Line2D([0], [0], marker='s', color='w', label='W_Q_1', markerfacecolor='black', markersize=8)
    ])

    # Plot W_O_0 statistics
    plot_stats(axes[1, 0], memory_lengths_over_epochs['W_O_0'], direction_color_maps, ['o', 'o', 'o'], 'W_O_0')
    axes[1, 0].set_title("W_O_0 Statistics")
    axes[1, 0].legend(handles=[
        plt.Line2D([0], [0], marker='o', color='w', label='W_O_0', markerfacecolor='black', markersize=8)
    ])

    # Plot W_O_1 statistics
    plot_stats(axes[1, 1], memory_lengths_over_epochs['W_O_1'], direction_color_maps, ['o', 'o', 'o'], 'W_O_1')
    axes[1, 1].set_title("W_O_1 Statistics")
    axes[1, 1].legend(handles=[
        plt.Line2D([0], [0], marker='o', color='w', label='W_O_1', markerfacecolor='black', markersize=8)
    ])

    # Add direction legend
    direction_labels = ['a_plus', 'a_minus', 'x_f', 'x_r']
    direction_handles = [plt.Line2D([0], [0], color=cmap(0.6), lw=3, label=label) 
                         for cmap, label in zip(direction_color_maps, direction_labels)]
    direction_legend_ax = fig.add_axes([0.85, 0.6, 0.05, 0.3])
    direction_legend_ax.axis('off')  # Hide the axes
    direction_legend_ax.legend(handles=direction_handles, loc='center', title="Direction")

    # Add linestyle legend
    linestyle_ax = fig.add_axes([0.85, 0.2, 0.05, 0.2])
    linestyle_ax.axis('off')  # Hide the axes
    linestyle_ax.legend(handles=[
        plt.Line2D([0], [0], color='black', linestyle='-', label='Avg'),
        plt.Line2D([0], [0], color='black', linestyle='--', label='Min'),
        plt.Line2D([0], [0], color='black', linestyle='-.', label='Max')
    ], loc='center')

    plt.tight_layout(rect=[0, 0, 0.8, 1])

    create_dir_if_not_exists('Figures')
    filename = f'Figures/projection_statistics_u{u}_K{K}_T{T}_O{O}_d{d}_H0{H_0}_H1{H_1}_sigma0{sigma_0}_sigma1{sigma_1}_epochs{num_epochs}.png'
    plt.savefig(filename)
    plt.show()

def plot_gradient_and_cosines_statistics(gradient_info, cosine_values, u, K, T, O, d, H_0, H_1, sigma_0, sigma_1, num_epochs):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))  # Change layout to 2x2
    epochs = np.arange(1, num_epochs + 1)

    param_names = ['W_O_0', 'W_K_0', 'W_Q_0', 'W_O_1', 'W_K_1', 'W_Q_1']
    color_maps = [plt.cm.Blues, plt.cm.Reds, plt.cm.Greens, plt.cm.Purples, plt.cm.Oranges, plt.cm.Greys]
    marker_styles = ['o', 's', 'x', '^', 'p', '*']

    # Plot gradients for W_O_0, W_K_0, W_Q_0
    for i, param in enumerate(param_names[:3]):  # W_O_0, W_K_0, W_Q_0
        axes[0, 0].plot(epochs, gradient_info[param], color=color_maps[i](0.6), 
                        linestyle='-', marker=marker_styles[i], label=param)
    axes[0, 0].set_title("Gradient Norms: First layer")
    axes[0, 0].set_xlabel('Epoch')
    axes[0, 0].set_ylabel('Gradient Norm')

    # Plot gradients for W_O_1, W_K_1, W_Q_1
    for i, param in enumerate(param_names[3:]):  # W_O_1, W_K_1, W_Q_1
        axes[0, 1].plot(epochs, gradient_info[param], color=color_maps[i](0.6), 
                        linestyle='-', marker=marker_styles[i], label=param)
    axes[0, 1].set_title("Gradient Norms: Second layer")
    axes[0, 1].set_xlabel('Epoch')
    axes[0, 1].set_ylabel('Gradient Norm')

    # Plot cosine values for W_O_0, W_K_0, W_Q_0
    for i, param in enumerate(param_names[:3]):  # W_O_0, W_K_0, W_Q_0
        min_val = np.array([v['min'] for v in cosine_values[param]['cosine']])
        max_val = np.array([v['max'] for v in cosine_values[param]['cosine']])
        mean_val = np.array([v['avg'] for v in cosine_values[param]['cosine']])

        axes[1, 0].plot(epochs, mean_val, color=color_maps[i](0.8), linestyle='-')
        axes[1, 0].plot(epochs, min_val, color=color_maps[i](0.8), linestyle='--')
        axes[1, 0].plot(epochs, max_val, color=color_maps[i](0.8), linestyle='-.')

    axes[1, 0].set_title("Cosine Similarities: First Layer")
    axes[1, 0].set_xlabel('Epoch')
    axes[1, 0].set_ylabel('Cosine Similarity')

    # Plot cosine values for W_O_1, W_K_1, W_Q_1
    for i, param in enumerate(param_names[3:]):  # W_O_1, W_K_1, W_Q_1
        min_val = np.array([v['min'] for v in cosine_values[param]['cosine']])
        max_val = np.array([v['max'] for v in cosine_values[param]['cosine']])
        mean_val = np.array([v['avg'] for v in cosine_values[param]['cosine']])

        axes[1, 1].plot(epochs, mean_val, color=color_maps[i](0.8), linestyle='-')
        axes[1, 1].plot(epochs, min_val, color=color_maps[i](0.8), linestyle='--')
        axes[1, 1].plot(epochs, max_val, color=color_maps[i](0.8), linestyle='-.')

    axes[1, 1].set_title("Cosine Similarities: Second Layer")
    axes[1, 1].set_xlabel('Epoch')
    axes[1, 1].set_ylabel('Cosine Similarity')

    # Add linestyle legend on the right side for Avg, Min, Max
    linestyle_ax = fig.add_axes([0.85, 0.2, 0.05, 0.2])
    linestyle_ax.axis('off')  # Hide the axes
    linestyle_ax.legend(handles=[
        plt.Line2D([0], [0], color='black', linestyle='-', label='Avg'),
        plt.Line2D([0], [0], color='black', linestyle='--', label='Min'),
        plt.Line2D([0], [0], color='black', linestyle='-.', label='Max')
    ], loc='center')

    # Set legend in each subplot to display only matrix names (param)
    for ax in axes.flatten():
        handles, labels = ax.get_legend_handles_labels()
        # Filter the unique matrix names for legend (W_O_0, W_K_0, etc.)
        unique_labels = {label: handle for handle, label in zip(handles, labels)}
        ax.legend(unique_labels.values(), unique_labels.keys())

    plt.tight_layout(rect=[0, 0, 0.8, 1])  # Adjust layout for the legend space

    create_dir_if_not_exists('Figures')
    filename = f'Figures/gradient_and_cosines_statistics_u{u}_K{K}_T{T}_O{O}_d{d}_H0{H_0}_H1{H_1}_sigma0{sigma_0}_sigma1{sigma_1}_epochs{num_epochs}.png'
    plt.savefig(filename)
    plt.show()

def plot_loss_generation(training_losses, zero_one_losses, ICL_zero_one_losses, d, H_0, H_1, K, T, O, sigma_0, sigma_1, learning_rate, batch_size):
    fig, axes = plt.subplots(3, 1, figsize=(10, 8))

    # Plot Training Loss
    axes[0].plot(training_losses, marker='x', color='blue', label='Training Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Training Loss')
    axes[0].set_title('Training Loss over Epochs')
    axes[0].grid(True)

    # Plot Test 0-1 Loss
    axes[1].plot(zero_one_losses, marker='o', color='red', label='CFGs 0-1 Loss')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('Test 0-1 Loss')
    axes[1].set_title('Test 0-1 Loss over Epochs')
    axes[1].grid(True)

    # Plot ICL 0-1 Loss
    axes[2].plot(ICL_zero_one_losses, marker='o', color='purple', label='ICL 0-1 Loss')
    axes[2].set_xlabel('Epoch')
    axes[2].set_ylabel('ICL 0-1 Loss')
    axes[2].set_title('ICL 0-1 Loss over Epochs')
    axes[2].grid(True)

    plt.tight_layout()

    create_dir_if_not_exists('Figures')
    filename = f'Figures/loss_d{d}_H0{H_0}_H1{H_1}_K{K}_T{T}_O{O}_sigma0{sigma_0}_sigma1{sigma_1}_lr{learning_rate}_bs{batch_size}.png'
    plt.savefig(filename)
    plt.show()
    plt.close()

def plot_attention_maps(attention_maps_0, attention_maps_1, u, K, T, O, d, H_0, H_1, sigma_0, sigma_1, num_epochs):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Define color maps for attention intensity
    cmap_0 = plt.cm.Blues
    cmap_1 = plt.cm.Reds

    # Function to plot attention maps
    def plot_attention_map(ax, attn_maps, cmap, title):
        for idx, attn_map in enumerate(attn_maps):
            attn_map = torch.tensor(attn_map).cpu().numpy()
            ax.imshow(attn_map, cmap=cmap, alpha=0.5)
            # Set the ticks to be every 5th element, you can adjust this number based on your map size
            ax.set_xticks(range(0, attn_map.shape[1], 5))
            ax.set_yticks(range(0, attn_map.shape[0], 5))
        ax.set_title(title)
        ax.set_xlabel('Keys')
        ax.set_ylabel('Queries')

    # Plot Initial Attention Maps for Layer 0
    plot_attention_map(axes[0, 0], attention_maps_0[0], cmap_0, "Initial Layer 0 Attention Map")

    # Plot Initial Attention Maps for Layer 1
    plot_attention_map(axes[0, 1], attention_maps_1[0], cmap_1, "Initial Layer 1 Attention Map")
    
    # Plot Final Attention Map for Layer 0
    plot_attention_map(axes[1, 0], attention_maps_0[-1], cmap_0, "Final Layer 0 Attention Map")

    # Plot Final Attention Map for Layer 1
    plot_attention_map(axes[1, 1], attention_maps_1[-1], cmap_1, "Final Layer 1 Attention Map")

    # Add color bars for final maps
    def add_color_bar(fig, cmap, label, cax):
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=0, vmax=1))
        cbar = fig.colorbar(sm, cax=cax)
        cbar.set_label(label, rotation=270, labelpad=8)

    cbar_ax_0 = fig.add_axes([0.92, 0.55, 0.02, 0.35])
    add_color_bar(fig, cmap_0, 'Attention Intensity', cbar_ax_0)

    cbar_ax_1 = fig.add_axes([0.92, 0.15, 0.02, 0.35])
    add_color_bar(fig, cmap_1, 'Attention Intensity', cbar_ax_1)

    plt.tight_layout(rect=[0, 0, 0.9, 1])
    filename = f'Figures/attention_maps_u{u}_K{K}_T{T}_O{O}_d{d}_H0{H_0}_H1{H_1}_sigma0{sigma_0}_sigma1{sigma_1}_epochs{num_epochs}.png'
    plt.savefig(filename)
    plt.show()

# Code for W2V
############################################################

def print_epoch_stats_w2v(current_epoch, stats_per_matrix, num_epochs, training_loss, ICL_zero_one_accuracy, gradient_info):
    print(f"Epoch [{current_epoch}/{num_epochs}], Training Loss: {training_loss:.4f}")
    print(f'Test ICL Accuracy: {ICL_zero_one_accuracy * 100:.2f}%')

    # Print Projection Lengths for all matrices (avg, min, max for x_plus, x_minus, xf; single value for b)
    print("\nProjection Lengths:")
    for matrix, directions_stats in stats_per_matrix.items():
        print(f"{matrix} Projections:")
        for direction, stats in directions_stats.items():
            if direction == 'b':
                print(f"  {direction}: {stats['avg']:.4f}")  # Single value for b
            else:
                print(f"  {direction}: Avg = {stats['avg']:.4f}, Min = {stats['min']:.4f}, Max = {stats['max']:.4f}")

    # Print Gradient Norms
    print("\nGradient Norms:")
    for matrix, gradient_norms in gradient_info.items():
        print(f"  {matrix}: {gradient_norms[-1]:.4f}")

def plot_projection_statistics_w2v(stats_per_matrix, u, b_label, d, K, J_tr, L, learning_rate, batch_size, num_epochs):
    def plot_stats(ax, stats_data, color_maps, marker_style, label):
        epochs = np.arange(1, num_epochs + 1)

        for direction_idx, (direction, color_map) in enumerate(zip(stats_data.keys(), color_maps)):
            avg_values = []
            min_values = []
            max_values = []

            for epoch in range(num_epochs):
                avg_values.append(stats_data[direction]['avg'])
                min_values.append(stats_data[direction]['min'])
                max_values.append(stats_data[direction]['max'])

            # For the non-b directions, plot avg, min, and max
            if direction != 'b':
                avg_values = np.array(avg_values)
                min_values = np.array(min_values)
                max_values = np.array(max_values)

                ax.plot(epochs, avg_values, color=color_map(0.6), linestyle='-', label=f'{label} {direction} Avg', marker=marker_style[0])
                ax.plot(epochs, min_values, color=color_map(0.6), linestyle='--', label=f'{label} {direction} Min', marker=marker_style[1])
                ax.plot(epochs, max_values, color=color_map(0.6), linestyle='-.', label=f'{label} {direction} Max', marker=marker_style[2])
            else:  # For 'b' direction, plot only a single line
                avg_values = np.array(avg_values)
                ax.plot(epochs, avg_values, color=color_map(0.6), linestyle='-', label=f'{label} b', marker=marker_style[0])

        ax.set_xlabel('Epoch')
        ax.set_ylabel('Projection Length')

    fig, axes = plt.subplots(2, 1, figsize=(8, 8))

    # Color maps correspond to four directions: x_plus, x_minus, xf, b
    direction_color_maps = [plt.cm.Blues, plt.cm.Reds, plt.cm.Greens, plt.cm.Purples]

    # Plot W_K_0 and W_Q_0 statistics on the first subplot
    plot_stats(axes[0], stats_per_matrix['W_K_0'], direction_color_maps, ['o', 'o', 'o'], 'W_K_0')
    plot_stats(axes[0], stats_per_matrix['W_Q_0'], direction_color_maps, ['s', 's', 's'], 'W_Q_0')

    axes[0].set_title("W_K_0 / W_Q_0 Statistics")
    axes[0].legend(handles=[
        plt.Line2D([0], [0], marker='o', color='w', label='W_K_0', markerfacecolor='black', markersize=8),
        plt.Line2D([0], [0], marker='s', color='w', label='W_Q_0', markerfacecolor='black', markersize=8)
    ])

    # Plot W_K_1 and W_Q_1 statistics on the second subplot
    plot_stats(axes[1], stats_per_matrix['W_K_1'], direction_color_maps, ['o', 'o', 'o'], 'W_K_1')
    plot_stats(axes[1], stats_per_matrix['W_Q_1'], direction_color_maps, ['s', 's', 's'], 'W_Q_1')

    axes[1].set_title("W_K_1 / W_Q_1 Statistics")
    axes[1].legend(handles=[
        plt.Line2D([0], [0], marker='o', color='w', label='W_K_1', markerfacecolor='black', markersize=8),
        plt.Line2D([0], [0], marker='s', color='w', label='W_Q_1', markerfacecolor='black', markersize=8)
    ])

    # Add direction legend
    direction_labels = ['x_plus', 'x_minus', 'b', 'x_f']
    direction_handles = [plt.Line2D([0], [0], color=cmap(0.6), lw=3, label=label)
                         for cmap, label in zip(direction_color_maps, direction_labels)]
    direction_legend_ax = fig.add_axes([0.85, 0.6, 0.05, 0.3])
    direction_legend_ax.axis('off')  # Hide the axes
    direction_legend_ax.legend(handles=direction_handles, loc='center', title="Direction")

    # Add linestyle legend
    linestyle_ax = fig.add_axes([0.85, 0.2, 0.05, 0.2])
    linestyle_ax.axis('off')  # Hide the axes
    linestyle_ax.legend(handles=[
        plt.Line2D([0], [0], color='black', linestyle='-', label='Avg'),
        plt.Line2D([0], [0], color='black', linestyle='--', label='Min'),
        plt.Line2D([0], [0], color='black', linestyle='-.', label='Max')
    ], loc='center')

    plt.tight_layout(rect=[0, 0, 0.8, 1])

    create_dir_if_not_exists('Figures')
    filename = f'Figures/w2v_projection_statistics_u{u}_b{b_label}_d{d}_K{K}_J{J_tr}_L{L}_lr{learning_rate}_bs{batch_size}_epochs{num_epochs}.jpg'
    plt.savefig(filename)
    plt.show()

def record_memory_lengths_over_epochs_w2v(directions, model, recorded_matrices, gradient_info):
    # Initialize memory_lengths for each matrix
    memory_lengths = {
        'W_K_0': [], 'W_Q_0': [],
        'W_K_1': [], 'W_Q_1': []
    }

    # Initialize stats_per_matrix for each direction
    stats_per_matrix = {
        key: {direction: {'avg': 0, 'min': float('inf'), 'max': float('-inf')}
              for direction in directions.keys()}
        for key in memory_lengths.keys()
    }

    # Loop over model parameters to compute projections for each matrix
    for name, W_matrix in model.named_parameters():
        if "W_K" in name or "W_Q" in name:
            key = name.split('.')[0]  # Get the key

            # Store projection lengths for each direction
            proj_lengths = {direction: [] for direction in directions.keys()}
            projection_b = torch.matmul(W_matrix, directions['b'][-1])
            proj_length_b = torch.norm(projection_b, p=2).item()
            proj_lengths['b'].append(proj_length_b)

            # Loop over each direction and compute projection lengths and cosine similarities
            for k in range(len(directions['x_plus'])):
                # Compute projection lengths for all directions
                for direction in directions.keys():
                    if direction == 'b':
                        pass
                    else:
                        projection = torch.matmul(W_matrix, directions[direction][k])
                        proj_length = torch.norm(projection, p=2).item()
                        proj_lengths[direction].append(proj_length)

            # Store average, min, max projection lengths for each direction
            for direction in directions.keys():
                if direction == 'b':
                    avg_proj_length = proj_lengths[direction][-1]
                    stats_per_matrix[key][direction]['avg'] = avg_proj_length
                else:
                    avg_proj_length = np.mean(proj_lengths[direction])
                    min_proj_length = np.min(proj_lengths[direction])
                    max_proj_length = np.max(proj_lengths[direction])
                    stats_per_matrix[key][direction]['avg'] = avg_proj_length
                    stats_per_matrix[key][direction]['min'] = min_proj_length
                    stats_per_matrix[key][direction]['max'] = max_proj_length

            # Append projection lengths for all directions in this epoch to memory_lengths[key]
            # Make sure all four directions are recorded
            memory_lengths[key].append([proj_lengths['x_plus'], proj_lengths['x_minus'], proj_lengths['xf'], proj_lengths['b']])

    # Record gradient norms for each parameter
    for name, param in model.named_parameters():
        if "W_K" in name or "W_Q" in name:
            if param.grad is not None:
                param_norm = param.grad.norm(2).item()
                gradient_info[name].append(param_norm)
            else:
                print(f"Warning: {name}'s gradient is {param.grad}!")

    # Update recorded matrices with current memory lengths
    for key in recorded_matrices:
        recorded_matrices[key].append(memory_lengths[key])

    return recorded_matrices, stats_per_matrix, gradient_info

def record_directions_w2v(U, K, d):
    directions = {
        'x_plus': [],
        'x_minus':[],
        'b': [],
        'xf': []
    }
    b = U[:, -1]
    b = b / torch.norm(b, p=2)
    directions['b'].append(b)
    U_new = torch.zeros(d, 3*K+2)
    U_new[:, -2] = b
    U_new[:, -1] = -b
    for k in range(K):
        x_plus_k = U[:, k] + U[:, -1]
        x_minus_k = U[:, k] - U[:, -1]    
        xf_k = - U[:, k] # -a_k

        x_plus_k = x_plus_k / torch.norm(x_plus_k, p=2)
        x_minus_k = x_minus_k / torch.norm(x_minus_k, p=2)
        xf_k = xf_k / torch.norm(xf_k, p=2)

        U_new[:, 3*k] = x_plus_k
        U_new[:, 3*k + 1] = x_minus_k
        U_new[:, 3*k + 2] = xf_k

        directions['x_plus'].append(x_plus_k)
        directions['x_minus'].append(x_minus_k)
        directions['xf'].append(xf_k)

    return directions, U_new

def plot_loss_generation_w2v(training_losses, ICL_zero_one_losses, u, b_label, d, K, J_tr, L, learning_rate, batch_size, num_epochs):
    fig, axes = plt.subplots(2, 1, figsize=(8, 8))

    # Plot Training Loss
    axes[0].plot(training_losses, marker='x', color='blue', label='Training Loss')
    axes[0].set_xlabel('Epoch')
    axes[0].set_ylabel('Training Loss')
    axes[0].set_title('Training Loss over Epochs')
    axes[0].grid(True)

    # Plot ICL 0-1 Loss
    axes[1].plot(ICL_zero_one_losses, marker='o', color='purple', label='ICL 0-1 Loss')
    axes[1].set_xlabel('Epoch')
    axes[1].set_ylabel('ICL 0-1 Loss')
    axes[1].set_title('ICL 0-1 Loss over Epochs')
    axes[1].grid(True)

    plt.tight_layout()

    create_dir_if_not_exists('Figures')
    filename = f'Figures/w2v_loss_u{u}_b{b_label}_d{d}_K{K}_J{J_tr}_L{L}_lr{learning_rate}_bs{batch_size}_epochs{num_epochs}.jpg'
    plt.savefig(filename)
    plt.show()
    plt.close()

def plot_attention_maps_w2v(attention_maps_0, attention_maps_1, u, b_label, d, K, J_tr, L, learning_rate, batch_size, num_epochs):
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # Define color maps for attention intensity
    cmap_0 = plt.cm.Blues
    cmap_1 = plt.cm.Reds

    # Function to plot attention maps
    def plot_attention_map(ax, attn_maps, cmap, title):
        for idx, attn_map in enumerate(attn_maps):
            attn_map = torch.tensor(attn_map).cpu().numpy()
            ax.imshow(attn_map, cmap=cmap, alpha=0.5)
            # Set the ticks to be every 5th element, you can adjust this number based on your map size
            ax.set_xticks(range(0, attn_map.shape[1], 5))
            ax.set_yticks(range(0, attn_map.shape[0], 5))
        ax.set_title(title)
        ax.set_xlabel('Keys')
        ax.set_ylabel('Queries')

    # Plot Initial Attention Maps for Head 0
    plot_attention_map(axes[0, 0], attention_maps_0[0], cmap_0, "Initial Head 0 Attention Map")

    # Plot Initial Attention Maps for Head 1
    plot_attention_map(axes[0, 1], attention_maps_1[0], cmap_1, "Initial Head 1 Attention Map")
    
    # Plot Final Attention Map for Head 0
    plot_attention_map(axes[1, 0], attention_maps_0[-1], cmap_0, "Final Head 0 Attention Map")

    # Plot Final Attention Map for Head 1
    plot_attention_map(axes[1, 1], attention_maps_1[-1], cmap_1, "Final Head 1 Attention Map")

    # Add color bars for final maps
    def add_color_bar(fig, cmap, label, cax):
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=0, vmax=1))
        cbar = fig.colorbar(sm, cax=cax)
        cbar.set_label(label, rotation=270, labelpad=10)

    cbar_ax_0 = fig.add_axes([0.92, 0.55, 0.02, 0.35])
    add_color_bar(fig, cmap_0, 'Attention Intensity', cbar_ax_0)

    cbar_ax_1 = fig.add_axes([0.92, 0.15, 0.02, 0.35])
    add_color_bar(fig, cmap_1, 'Attention Intensity', cbar_ax_1)

    plt.tight_layout(rect=[0, 0, 0.9, 1])
    filename = f'Figures/w2v_attention_maps_u{u}_b{b_label}_d{d}_K{K}_J{J_tr}_L{L}_lr{learning_rate}_bs{batch_size}_epochs{num_epochs}.jpg'
    plt.savefig(filename)
    plt.show()

# Code for W2V - One head version
############################################################

def print_epoch_stats_w2v_onehead(current_epoch, stats_per_matrix, num_epochs, training_loss, ICL_zero_one_accuracy, gradient_info):
    print(f"Epoch [{current_epoch}/{num_epochs}], Training Loss: {training_loss:.4f}")
    print(f'Test ICL Accuracy: {ICL_zero_one_accuracy * 100:.2f}%')

    # Print Projection Lengths for all matrices (avg, min, max for x_plus, x_minus, xf; single value for b)
    print("\nProjection Lengths:")
    for matrix, directions_stats in stats_per_matrix.items():
        print(f"{matrix} Projections:")
        for direction, stats in directions_stats.items():
            if direction == 'b':
                print(f"  {direction}: {stats['avg']:.4f}")  # Single value for b
            else:
                print(f"  {direction}: Avg = {stats['avg']:.4f}, Min = {stats['min']:.4f}, Max = {stats['max']:.4f}")

    # Print Gradient Norms
    print("\nGradient Norms:")
    for matrix, gradient_norms in gradient_info.items():
        print(f"  {matrix}: {gradient_norms[-1]:.4f}")

def plot_projection_statistics_w2v_onehead(stats_per_matrix, u, b_label, sigma_p, d, K, J_tr, L, learning_rate, batch_size, num_epochs, gamma, weight_decay):
    def plot_stats(ax, stats_data, direction, color_map, marker_style, label):
        epochs = np.arange(1, num_epochs + 1)
        avg_values = []
        min_values = []
        max_values = []

        for epoch in range(num_epochs):
            avg_values.append(stats_data['avg'][epoch])
            if direction != 'b':
                min_values.append(stats_data['min'][epoch])
                max_values.append(stats_data['max'][epoch])

        # For the non-b directions, plot avg, min, and max
        if direction != 'b':
            avg_values = np.array(avg_values)
            min_values = np.array(min_values)
            max_values = np.array(max_values)

            ax.plot(epochs, avg_values, color=color_map(0.6), linestyle='-', label=f'{label} {direction} Avg', marker=marker_style[0])
            ax.plot(epochs, min_values, color=color_map(0.6), linestyle='--', label=f'{label} {direction} Min', marker=marker_style[1])
            ax.plot(epochs, max_values, color=color_map(0.6), linestyle='-.', label=f'{label} {direction} Max', marker=marker_style[2])
        else:  # For 'b' direction, plot only a single line
            avg_values = np.array(avg_values)
            ax.plot(epochs, avg_values, color=color_map(0.6), linestyle='-', label=f'{label} b', marker=marker_style[0])

        ax.set_xlabel('Epoch')
        ax.set_ylabel('Projection Length')

    fig, axes = plt.subplots(2, 3, figsize=(16, 8))

    # Color maps correspond to four directions: x_plus, x_minus, xf, b
    direction_color_maps = [plt.cm.Blues, plt.cm.Reds, plt.cm.Greens, plt.cm.Purples]

    # Plot W_K and W_Q statistics on the first subplot
    plot_stats(axes[0, 0], stats_per_matrix['W_K']['x_plus'], 'x_plus', direction_color_maps[0], ['o', 'o', 'o'], 'W_K')
    plot_stats(axes[0, 0], stats_per_matrix['W_K']['x_minus'], 'x_minus', direction_color_maps[1], ['o', 'o', 'o'], 'W_K')
    plot_stats(axes[0, 0], stats_per_matrix['W_Q']['x_plus'], 'x_plus', direction_color_maps[0], ['s', 's', 's'], 'W_Q')
    plot_stats(axes[0, 0], stats_per_matrix['W_Q']['x_minus'], 'x_minus', direction_color_maps[1], ['s', 's', 's'], 'W_Q')
    axes[0, 0].set_title("W_K / W_Q on x^±")
    axes[0, 0].legend(handles=[
        plt.Line2D([0], [0], marker='o', color='w', label='W_K', markerfacecolor='black', markersize=6),
        plt.Line2D([0], [0], marker='s', color='w', label='W_Q', markerfacecolor='black', markersize=6)
    ])
    # Plot W_K and W_Q statistics on the second subplot
    plot_stats(axes[0, 1], stats_per_matrix['W_K']['b'], 'b', direction_color_maps[2], ['o', 'o', 'o'], 'W_K')
    plot_stats(axes[0, 1], stats_per_matrix['W_Q']['b'], 'b', direction_color_maps[2], ['s', 's', 's'], 'W_Q')
    axes[0, 1].set_title("W_K / W_Q on b")
    axes[0, 1].legend(handles=[
        plt.Line2D([0], [0], marker='o', color='w', label='W_K', markerfacecolor='black', markersize=6),
        plt.Line2D([0], [0], marker='s', color='w', label='W_Q', markerfacecolor='black', markersize=6)
    ])
    # Plot W_K and W_Q statistics on the third subplot
    plot_stats(axes[0, 2], stats_per_matrix['W_K']['xf'], 'xf', direction_color_maps[3], ['o', 'o', 'o'], 'W_K')
    plot_stats(axes[0, 2], stats_per_matrix['W_Q']['xf'], 'xf', direction_color_maps[3], ['s', 's', 's'], 'W_Q')
    axes[0, 2].set_title("W_K / W_Q on x_f")
    axes[0, 2].legend(handles=[
        plt.Line2D([0], [0], marker='o', color='w', label='W_K', markerfacecolor='black', markersize=6),
        plt.Line2D([0], [0], marker='s', color='w', label='W_Q', markerfacecolor='black', markersize=6)
    ])


    # Plot WO statistics on the first subplot
    plot_stats(axes[1, 0], stats_per_matrix['W_O']['x_plus'], 'x_plus', direction_color_maps[0], ['o', 'o', 'o'], 'W_O')
    plot_stats(axes[1, 0], stats_per_matrix['W_O']['x_minus'], 'x_minus', direction_color_maps[1], ['o', 'o', 'o'], 'W_O')
    
    axes[1, 0].set_title("W_O on x^±")
    axes[1, 0].legend(handles=[
        plt.Line2D([0], [0], marker='o', color='w', label='W_O', markerfacecolor='black', markersize=6),
    ])
    # Plot W_K and W_Q statistics on the second subplot
    plot_stats(axes[1, 1], stats_per_matrix['W_O']['b'], 'b', direction_color_maps[2], ['o', 'o', 'o'], 'W_O')
    axes[1, 1].set_title("W_O on b")
    axes[1, 1].legend(handles=[
        plt.Line2D([0], [0], marker='o', color='w', label='W_O', markerfacecolor='black', markersize=6),
    ])
    # Plot W_K and W_Q statistics on the third subplot
    plot_stats(axes[1, 2], stats_per_matrix['W_O']['xf'], 'xf', direction_color_maps[3], ['o', 'o', 'o'], 'W_O')
    axes[1, 2].set_title("W_O on x_f")
    axes[1, 2].legend(handles=[
        plt.Line2D([0], [0], marker='o', color='w', label='W_O', markerfacecolor='black', markersize=6)
    ])

    # Add direction legend
    direction_labels = ['x_plus', 'x_minus', 'b', 'x_f']
    direction_handles = [plt.Line2D([0], [0], color=cmap(0.6), lw=3, label=label)
                         for cmap, label in zip(direction_color_maps, direction_labels)]
    direction_legend_ax = fig.add_axes([0.85, 0.6, 0.05, 0.3])
    direction_legend_ax.axis('off')  # Hide the axes
    direction_legend_ax.legend(handles=direction_handles, loc='center', title="Direction")

    # Add linestyle legend
    linestyle_ax = fig.add_axes([0.85, 0.2, 0.05, 0.2])
    linestyle_ax.axis('off')  # Hide the axes
    linestyle_ax.legend(handles=[
        plt.Line2D([0], [0], color='black', linestyle='-', label='Avg'),
        plt.Line2D([0], [0], color='black', linestyle='--', label='Min'),
        plt.Line2D([0], [0], color='black', linestyle='-.', label='Max')
    ], loc='center')

    plt.tight_layout(rect=[0, 0, 0.8, 1])

    create_dir_if_not_exists('Figures')
    filename = f'Figures/w2v_onehead_projection_statistics_u{u}_b{b_label}_noise{sigma_p}_d{d}_K{K}_J{J_tr}_L{L}_lr{learning_rate}_bs{batch_size}_epochs{num_epochs}_gamma{gamma}_wd{weight_decay}.jpg'
    plt.savefig(filename)
    plt.show()

def plot_projection_statistics_w2v_onehead_log(stats_per_matrix, u, b_label, sigma_p, d, K, J_tr, L, learning_rate, batch_size, num_epochs, gamma, weight_decay):
    def plot_stats(ax, stats_data, direction, color_map, marker_style, label):
        epochs = np.arange(1, num_epochs + 1)
        avg_values = []

        for epoch in range(num_epochs):
            avg_values.append(stats_data['avg'][epoch])

        # Convert lists to arrays
        avg_values = np.array(avg_values)

        # Plot avg values for each direction
        ax.plot(epochs, avg_values, color=color_map(0.6), linestyle='-', label=f'{label} {direction}', marker=marker_style[0], linewidth=4)

        # Set x and y axis labels
        ax.set_xlabel('Epoch', fontsize=20)
        ax.set_ylabel('Projection Length', fontsize=20)

        # Use log scale for better visualization of small changes
        ax.set_yscale('log')

        # Format y-axis labels with 10^x format
        ax.yaxis.set_major_formatter(LogFormatterExponent(base=10))

        # Ensure the ticks themselves are displayed as regular numbers
        ax.yaxis.set_minor_formatter(ScalarFormatter())
        ax.yaxis.set_major_formatter(ScalarFormatter())

    fig, axes = plt.subplots(3, 4, figsize=(36, 18))  # Adjust the layout to (3, 4)

    # Color maps for the different directions
    direction_color_maps = [plt.cm.Blues, plt.cm.Reds, plt.cm.Greens, plt.cm.Purples]
    direction_labels = ['x_plus', 'x_minus', 'b', 'x_f']

    # Plot W_K on the first row (axes[0])
    plot_stats(axes[0, 0], stats_per_matrix['W_K']['x_plus'], 'x_plus', direction_color_maps[0], ['o', 'o', 'o'], 'W_K')
    plot_stats(axes[0, 1], stats_per_matrix['W_K']['x_minus'], 'x_minus', direction_color_maps[1], ['o', 'o', 'o'], 'W_K')
    plot_stats(axes[0, 2], stats_per_matrix['W_K']['b'], 'b', direction_color_maps[2], ['o', 'o', 'o'], 'W_K')
    plot_stats(axes[0, 3], stats_per_matrix['W_K']['xf'], 'xf', direction_color_maps[3], ['o', 'o', 'o'], 'W_K')
    axes[0, 0].set_title("W_K on x^+", fontsize=25)
    axes[0, 0].legend(handles=[
        plt.Line2D([0], [0], color=cmap(0.6), lw=3, label=label) for cmap, label in zip(direction_color_maps, direction_labels)
    ])
    axes[0, 1].set_title("W_K on x^-", fontsize=25)
    axes[0, 2].set_title("W_K on b", fontsize=25)
    axes[0, 3].set_title("W_K on x_f", fontsize=25)

    # Plot W_Q on the second row (axes[1])
    plot_stats(axes[1, 0], stats_per_matrix['W_Q']['x_plus'], 'x_plus', direction_color_maps[0], ['s', 's', 's'], 'W_Q')
    plot_stats(axes[1, 1], stats_per_matrix['W_Q']['x_minus'], 'x_minus', direction_color_maps[1], ['s', 's', 's'], 'W_Q')
    plot_stats(axes[1, 2], stats_per_matrix['W_Q']['b'], 'b', direction_color_maps[2], ['s', 's', 's'], 'W_Q')
    plot_stats(axes[1, 3], stats_per_matrix['W_Q']['xf'], 'xf', direction_color_maps[3], ['s', 's', 's'], 'W_Q')
    axes[1, 0].set_title("W_Q on x^+", fontsize=25)
    axes[1, 1].set_title("W_Q on x^-", fontsize=25)
    axes[1, 2].set_title("W_Q on b", fontsize=25)
    axes[1, 3].set_title("W_Q on x_f", fontsize=25)

    # Plot W_O on the third row (axes[2])
    plot_stats(axes[2, 0], stats_per_matrix['W_O']['x_plus'], 'x_plus', direction_color_maps[0], ['o', 'o', 'o'], 'W_O')
    plot_stats(axes[2, 1], stats_per_matrix['W_O']['x_minus'], 'x_minus', direction_color_maps[1], ['o', 'o', 'o'], 'W_O')
    plot_stats(axes[2, 2], stats_per_matrix['W_O']['b'], 'b', direction_color_maps[2], ['o', 'o', 'o'], 'W_O')
    plot_stats(axes[2, 3], stats_per_matrix['W_O']['xf'], 'xf', direction_color_maps[3], ['o', 'o', 'o'], 'W_O')
    axes[2, 0].set_title("W_O on x^+", fontsize=25)
    axes[2, 1].set_title("W_O on x^-", fontsize=25)
    axes[2, 2].set_title("W_O on b", fontsize=25)
    axes[2, 3].set_title("W_O on x_f", fontsize=25)

    plt.tight_layout(rect=[0, 0, 1, 1])

    create_dir_if_not_exists('Figures')
    filename = f'Figures/log_w2v_onehead_projection_statistics_u{u}_b{b_label}_noise{sigma_p}_d{d}_K{K}_J{J_tr}_L{L}_lr{learning_rate}_bs{batch_size}_epochs{num_epochs}_gamma{gamma}_wd{weight_decay}.jpg'
    plt.savefig(filename)
    plt.show()

def record_memory_lengths_over_epochs_w2v_onehead(directions, model, recorded_matrices, gradient_info):
    # Initialize recorded_matrices structure if it's empty
    if not recorded_matrices:
        recorded_matrices = {
            'W_K': {dir: {'avg': [], 'min': [], 'max': []} for dir in directions.keys()},
            'W_Q': {dir: {'avg': [], 'min': [], 'max': []} for dir in directions.keys()},
            'W_O': {dir: {'avg': [], 'min': [], 'max': []} for dir in directions.keys()}
        }

    # Initialize stats_per_matrix for each direction (used temporarily during each epoch)
    stats_per_matrix = {
        key: {direction: {'avg': 0, 'min': float('inf'), 'max': float('-inf')}
              for direction in directions.keys()}
        for key in recorded_matrices.keys()
    }

    # Loop over model parameters to compute projections for each matrix
    for name, W_matrix in model.named_parameters():
        key = name.split('.')[0]  # Get the key (e.g., 'W_K', 'W_Q', or 'W_O')

        # Store projection lengths for each direction
        proj_lengths = {direction: [] for direction in directions.keys()}
        projection_b = torch.matmul(W_matrix, directions['b'][-1])
        proj_length_b = torch.norm(projection_b, p=2).item()
        proj_lengths['b'].append(proj_length_b)

        # Loop over each direction and compute projection lengths and cosine similarities
        for k in range(len(directions['x_plus'])):
            # Compute projection lengths for all directions
            for direction in directions.keys():
                if direction != 'b':  # Skip 'b' for non-'b' directions
                    projection = torch.matmul(W_matrix, directions[direction][k])
                    proj_length = torch.norm(projection, p=2).item()
                    proj_lengths[direction].append(proj_length)

        # Store average, min, max projection lengths for each direction
        for direction in directions.keys():
            if direction == 'b':
                avg_proj_length = proj_lengths[direction][-1]  # Only a single projection for 'b'
                stats_per_matrix[key][direction]['avg'] = avg_proj_length
            else:
                avg_proj_length = np.mean(proj_lengths[direction])
                min_proj_length = np.min(proj_lengths[direction])
                max_proj_length = np.max(proj_lengths[direction])
                stats_per_matrix[key][direction]['avg'] = avg_proj_length
                stats_per_matrix[key][direction]['min'] = min_proj_length
                stats_per_matrix[key][direction]['max'] = max_proj_length

        # Append projection lengths for all directions in this epoch to recorded_matrices
        for direction in directions.keys():
            recorded_matrices[key][direction]['avg'].append(stats_per_matrix[key][direction]['avg'])
            if direction != 'b':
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

def record_directions_w2v_onehead(U, K, d):
    directions = {
        'x_plus': [],
        'x_minus':[],
        'b': [],
        'xf': []
    }
    b = U[:, -1]
    b = b / torch.norm(b, p=2)
    directions['b'].append(b)
    U_new = torch.zeros(d, 2*K+2)
    U_new[:, -2] = -b
    U_new[:, -1] = b
    for k in range(K):
        x_plus_k = U[:, k] + U[:, -1]
        x_minus_k = U[:, k] - U[:, -1]
        xf_k = - U[:, k] # -a_k

        x_plus_k = x_plus_k / torch.norm(x_plus_k, p=2)
        x_minus_k = x_minus_k / torch.norm(x_minus_k, p=2)
        xf_k = xf_k / torch.norm(xf_k, p=2)

        U_new[:, 2*k] = x_plus_k
        U_new[:, 2*k + 1] = x_minus_k
        # U_new[:, 3*k + 2] = xf_k

        directions['x_plus'].append(x_plus_k)
        directions['x_minus'].append(x_minus_k)
        directions['xf'].append(xf_k)

    return directions, U_new

def plot_loss_generation_w2v_onehead(training_losses, ICL_zero_one_losses, u, b_label, sigma_p, d, K, J_tr, L, learning_rate, batch_size, num_epochs, gamma, weight_decay):
    fig, axes = plt.subplots(2, 1, figsize=(8, 8))

    # Plot Training Loss
    axes[0].plot(training_losses, marker='x', color='blue', label='Training Loss', linewidth=4)
    axes[0].set_xlabel('Epoch', fontsize=20)
    axes[0].set_ylabel('Training Loss', fontsize=20)
    axes[0].set_title('Training Loss over Epochs', fontsize=25)
    axes[0].grid(True)

    # Plot ICL 0-1 Loss
    axes[1].plot(ICL_zero_one_losses, marker='o', color='purple', label='ICL 0-1 Loss', linewidth=4)
    axes[1].set_xlabel('Epoch', fontsize=20)
    axes[1].set_ylabel('ICL 0-1 Loss', fontsize=20)
    axes[1].set_title('ICL 0-1 Loss over Epochs', fontsize=25)
    axes[1].grid(True)

    plt.tight_layout()

    create_dir_if_not_exists('Figures')
    filename = f'Figures/w2v_loss_u{u}_b{b_label}_noise{sigma_p}_d{d}_K{K}_J{J_tr}_L{L}_lr{learning_rate}_bs{batch_size}_epochs{num_epochs}_gamma{gamma}_wd{weight_decay}.jpg'
    plt.savefig(filename)
    plt.show()
    plt.close()

def plot_attention_maps_w2v_onehead(attention_maps, u, b_label, sigma_p, d, K, J_tr, L, learning_rate, batch_size, num_epochs, gamma, weight_decay):
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))

    # Define color maps for attention intensity
    cmap = plt.cm.Blues

    # Function to plot attention maps
    def plot_attention_map(ax, attn_maps, cmap, title):
        for idx, attn_map in enumerate(attn_maps):
            attn_map = torch.tensor(attn_map).cpu().numpy()
            ax.imshow(attn_map, cmap=cmap, alpha=0.5)
            # Set the ticks to be every 5th element, you can adjust this number based on your map size
            ax.set_xticks(range(0, attn_map.shape[1], 5))
            ax.set_yticks(range(0, attn_map.shape[0], 5))
        ax.set_title(title, fontsize=25)
        ax.set_xlabel('Keys', fontsize=20)
        ax.set_ylabel('Queries', fontsize=20)

    # Plot Initial Attention Maps for Head 0
    plot_attention_map(axes[0, 0], attention_maps[0], cmap, "Initial Head 0 Attention Map")

    # Plot Final Attention Map for Head 0
    plot_attention_map(axes[1, 0], attention_maps[-1], cmap, "Final Head 0 Attention Map")

    # Add color bars for final maps
    def add_color_bar(fig, cmap, label, cax):
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=0, vmax=1))
        cbar = fig.colorbar(sm, cax=cax)
        cbar.set_label(label, rotation=270, labelpad=10)

    cbar_ax = fig.add_axes([0.92, 0.55, 0.02, 0.35])
    add_color_bar(fig, cmap, 'Attention Intensity', cbar_ax)

    plt.tight_layout(rect=[0, 0, 0.9, 1])
    filename = f'Figures/w2v_attention_maps_u{u}_b{b_label}_noise{sigma_p}_d{d}_K{K}_J{J_tr}_L{L}_lr{learning_rate}_bs{batch_size}_epochs{num_epochs}_gamma{gamma}_wd{weight_decay}.jpg'
    plt.savefig(filename)
    plt.show()

def plot_gradient_statistics_w2v_onehead_log(gradient_info, u, b_label, sigma_p, d, K, J_tr, L, learning_rate, batch_size, num_epochs, gamma, weight_decay):
    fig, axes = plt.subplots(2, 1, figsize=(8, 8))  # Create two subplots
    epochs = np.arange(1, num_epochs + 1)

    param_names = ['W_K', 'W_Q', 'W_O']
    color_maps = [plt.cm.Blues, plt.cm.Reds, plt.cm.Greens]
    marker_styles = ['o', 's', 'x']

    # Plot W_K and W_Q in the first subplot [0]
    for i, param in enumerate(param_names[:2]):  # W_K and W_Q
        axes[0].plot(epochs, gradient_info[param], color=color_maps[i](0.6), 
                     linestyle='-', marker=marker_styles[i], label=param)

    axes[0].set_title("Gradients for W_K and W_Q", fontsize=25)
    axes[0].set_ylabel('Gradient Norm (log scale)', fontsize=20)
    axes[0].set_yscale('log')  # Use logarithmic scale for the y-axis
    axes[0].set_xlabel('Epoch', fontsize=20)

    # Set legend in the first subplot
    handles, labels = axes[0].get_legend_handles_labels()
    unique_labels = {label: handle for handle, label in zip(handles, labels)}
    axes[0].legend(unique_labels.values(), unique_labels.keys())

    # Plot W_O in the second subplot [1]
    axes[1].plot(epochs, gradient_info['W_O'], color=color_maps[2](0.6), 
                 linestyle='-', marker=marker_styles[2], label='W_O', linewidth=4)

    axes[1].set_title("Gradient for W_O", fontsize=25)
    axes[1].set_ylabel('Gradient Norm (log scale)', fontsize=20)
    axes[1].set_yscale('log')  # Logarithmic scale for the y-axis
    axes[1].set_xlabel('Epoch', fontsize=20)

    # Customizing the y-axis: scale large values differently
    axes[1].set_ylim([1e-4, gradient_info['W_O'][0]])  # Set y-axis limits for better visibility
    axes[1].set_yticks([1e-4, 1e-3, 1e-2, 1e-1, 1, gradient_info['W_O'][0]], fontsize=10)  # Customize y-axis ticks
    axes[1].get_yaxis().set_major_formatter(plt.ScalarFormatter())  # Use plain formatting

    plt.tight_layout(rect=[0, 0, 0.9, 1])  # Adjust layout for better spacing

    # Save the figure
    create_dir_if_not_exists('Figures')
    filename = f'Figures/log_gradient_w2v_statistics_u{u}_b{b_label}_noise{sigma_p}_d{d}_K{K}_J{J_tr}_L{L}_lr{learning_rate}_bs{batch_size}_epochs{num_epochs}_gamma{gamma}_wd{weight_decay}.jpg'
    plt.savefig(filename)
    plt.show()

def plot_gradient_statistics_w2v_onehead(gradient_info, u, b_label, sigma_p, d, K, J_tr, L, learning_rate, batch_size, num_epochs, gamma, weight_decay):
    fig, axes = plt.subplots(2, 1, figsize=(8, 8))  # Create two subplots
    epochs = np.arange(1, num_epochs + 1)

    param_names = ['W_K', 'W_Q', 'W_O']
    color_maps = [plt.cm.Blues, plt.cm.Reds, plt.cm.Greens]
    marker_styles = ['o', 's', 'x']

    # Plot W_K and W_Q in the first subplot [0]
    for i, param in enumerate(param_names[:2]):  # W_K and W_Q
        axes[0].plot(epochs, gradient_info[param], color=color_maps[i](0.6), 
                     linestyle='-', marker=marker_styles[i], label=param)

    axes[0].set_title("Gradients for W_K and W_Q", fontsize=25)
    axes[0].set_ylabel('Gradient Norm', fontsize=20)
    axes[0].set_xlabel('Epoch', fontsize=20)

    # Set legend in the first subplot
    handles, labels = axes[0].get_legend_handles_labels()
    unique_labels = {label: handle for handle, label in zip(handles, labels)}
    axes[0].legend(unique_labels.values(), unique_labels.keys())

    # Plot W_O in the second subplot [1]
    axes[1].plot(epochs, gradient_info['W_O'], color=color_maps[2](0.6), 
                 linestyle='-', marker=marker_styles[2], label='W_O', linewidth=4)

    axes[1].set_title("Gradient for W_O", fontsize=25)
    axes[1].set_ylabel('Gradient Norm', fontsize=20)
    axes[1].set_xlabel('Epoch', fontsize=20)

    # Customizing the y-axis: scale large values differently
    axes[1].set_ylim([1e-4, gradient_info['W_O'][0]])  # Set y-axis limits for better visibility
    axes[1].set_yticks([1e-4, 1e-3, 1e-2, 1e-1, 1, gradient_info['W_O'][0]], fontsize=18)  # Customize y-axis ticks
    axes[1].get_yaxis().set_major_formatter(plt.ScalarFormatter())  # Use plain formatting

    plt.tight_layout(rect=[0, 0, 0.9, 1])  # Adjust layout for better spacing

    # Save the figure
    create_dir_if_not_exists('Figures')
    filename = f'Figures/gradient_w2v_statistics_u{u}_b{b_label}_noise{sigma_p}_d{d}_K{K}_J{J_tr}_L{L}_lr{learning_rate}_bs{batch_size}_epochs{num_epochs}_gamma{gamma}_wd{weight_decay}.jpg'
    plt.savefig(filename)
    plt.show()

# Code for W2V - One head - Multi-label version
############################################################

def plot_projection_statistics_w2v_onehead_Kb(stats_per_matrix, u, b_label, sigma_p, d, K, J_tr, L, learning_rate, batch_size, num_epochs, gamma, weight_decay):
    def plot_stats(ax, stats_data, direction, color_map, marker_style, label):
        epochs = np.arange(1, num_epochs + 1)
        avg_values = []
        min_values = []
        max_values = []

        for epoch in range(num_epochs):
            avg_values.append(stats_data['avg'][epoch])
            min_values.append(stats_data['min'][epoch])
            max_values.append(stats_data['max'][epoch])

        # For the non-b directions, plot avg, min, and max
        avg_values = np.array(avg_values)
        min_values = np.array(min_values)
        max_values = np.array(max_values)

        ax.plot(epochs, avg_values, color=color_map(0.6), linestyle='-', label=f'{label} {direction} Avg', marker=marker_style[0])
        ax.plot(epochs, min_values, color=color_map(0.6), linestyle='--', label=f'{label} {direction} Min', marker=marker_style[1])
        ax.plot(epochs, max_values, color=color_map(0.6), linestyle='-.', label=f'{label} {direction} Max', marker=marker_style[2])

        ax.set_xlabel('Epoch')
        ax.set_ylabel('Projection Length')

    fig, axes = plt.subplots(2, 3, figsize=(24, 8))

    # Color maps correspond to four directions: x_plus, x_minus, xf, b
    direction_color_maps = [plt.cm.Blues, plt.cm.Reds, plt.cm.Greens, plt.cm.Purples]

    # Plot W_K and W_Q statistics on the first subplot
    plot_stats(axes[0, 0], stats_per_matrix['W_K']['x_plus'], 'x_plus', direction_color_maps[0], ['o', 'o', 'o'], 'W_K')
    plot_stats(axes[0, 0], stats_per_matrix['W_K']['x_minus'], 'x_minus', direction_color_maps[1], ['o', 'o', 'o'], 'W_K')
    plot_stats(axes[0, 0], stats_per_matrix['W_Q']['x_plus'], 'x_plus', direction_color_maps[0], ['s', 's', 's'], 'W_Q')
    plot_stats(axes[0, 0], stats_per_matrix['W_Q']['x_minus'], 'x_minus', direction_color_maps[1], ['s', 's', 's'], 'W_Q')
    axes[0, 0].set_title("W_K / W_Q on x^±")
    axes[0, 0].legend(handles=[
        plt.Line2D([0], [0], marker='o', color='w', label='W_K', markerfacecolor='black', markersize=6),
        plt.Line2D([0], [0], marker='s', color='w', label='W_Q', markerfacecolor='black', markersize=6)
    ])
    # Plot W_K and W_Q statistics on the second subplot
    plot_stats(axes[0, 1], stats_per_matrix['W_K']['b_k'], 'b_k', direction_color_maps[2], ['o', 'o', 'o'], 'W_K')
    plot_stats(axes[0, 1], stats_per_matrix['W_Q']['b_k'], 'b_k', direction_color_maps[2], ['s', 's', 's'], 'W_Q')
    axes[0, 1].set_title("W_K / W_Q on b_k")
    axes[0, 1].legend(handles=[
        plt.Line2D([0], [0], marker='o', color='w', label='W_K', markerfacecolor='black', markersize=6),
        plt.Line2D([0], [0], marker='s', color='w', label='W_Q', markerfacecolor='black', markersize=6)
    ])
    # Plot W_K and W_Q statistics on the third subplot
    plot_stats(axes[0, 2], stats_per_matrix['W_K']['xf'], 'xf', direction_color_maps[3], ['o', 'o', 'o'], 'W_K')
    plot_stats(axes[0, 2], stats_per_matrix['W_Q']['xf'], 'xf', direction_color_maps[3], ['s', 's', 's'], 'W_Q')
    axes[0, 2].set_title("W_K / W_Q on x_f")
    axes[0, 2].legend(handles=[
        plt.Line2D([0], [0], marker='o', color='w', label='W_K', markerfacecolor='black', markersize=6),
        plt.Line2D([0], [0], marker='s', color='w', label='W_Q', markerfacecolor='black', markersize=6)
    ])


    # Plot WO statistics on the first subplot
    plot_stats(axes[1, 0], stats_per_matrix['W_O']['x_plus'], 'x_plus', direction_color_maps[0], ['o', 'o', 'o'], 'W_O')
    plot_stats(axes[1, 0], stats_per_matrix['W_O']['x_minus'], 'x_minus', direction_color_maps[1], ['o', 'o', 'o'], 'W_O')
    
    axes[1, 0].set_title("W_O on x^±")
    axes[1, 0].legend(handles=[
        plt.Line2D([0], [0], marker='o', color='w', label='W_O', markerfacecolor='black', markersize=6),
    ])
    # Plot W_K and W_Q statistics on the second subplot
    plot_stats(axes[1, 1], stats_per_matrix['W_O']['b_k'], 'b_k', direction_color_maps[2], ['o', 'o', 'o'], 'W_O')
    axes[1, 1].set_title("W_O on bb_k")
    axes[1, 1].legend(handles=[
        plt.Line2D([0], [0], marker='o', color='w', label='W_O', markerfacecolor='black', markersize=6),
    ])
    # Plot W_K and W_Q statistics on the third subplot
    plot_stats(axes[1, 2], stats_per_matrix['W_O']['xf'], 'xf', direction_color_maps[3], ['o', 'o', 'o'], 'W_O')
    axes[1, 2].set_title("W_O on x_f")
    axes[1, 2].legend(handles=[
        plt.Line2D([0], [0], marker='o', color='w', label='W_O', markerfacecolor='black', markersize=6)
    ])

    # Add direction legend
    direction_labels = ['x_plus', 'x_minus', 'b_k', 'x_f']
    direction_handles = [plt.Line2D([0], [0], color=cmap(0.6), lw=3, label=label)
                         for cmap, label in zip(direction_color_maps, direction_labels)]
    direction_legend_ax = fig.add_axes([0.85, 0.6, 0.05, 0.3])
    direction_legend_ax.axis('off')  # Hide the axes
    direction_legend_ax.legend(handles=direction_handles, loc='center', title="Direction")

    # Add linestyle legend
    linestyle_ax = fig.add_axes([0.85, 0.2, 0.05, 0.2])
    linestyle_ax.axis('off')  # Hide the axes
    linestyle_ax.legend(handles=[
        plt.Line2D([0], [0], color='black', linestyle='-', label='Avg'),
        plt.Line2D([0], [0], color='black', linestyle='--', label='Min'),
        plt.Line2D([0], [0], color='black', linestyle='-.', label='Max')
    ], loc='center')

    plt.tight_layout(rect=[0, 0, 0.8, 1])

    create_dir_if_not_exists('Figures')
    filename = f'Figures/Kb_w2v_onehead_projection_statistics_u{u}_b{b_label}_noise{sigma_p}_d{d}_K{K}_J{J_tr}_L{L}_lr{learning_rate}_bs{batch_size}_epochs{num_epochs}_gamma{gamma}_wd{weight_decay}.jpg'
    plt.savefig(filename)
    plt.show()

def plot_projection_statistics_w2v_onehead_log_Kb(stats_per_matrix, u, b_label, sigma_p, d, K, J_tr, L, learning_rate, batch_size, num_epochs, gamma, weight_decay):
    def plot_stats(ax, stats_data, direction, color_map, marker_style, label):
        epochs = np.arange(1, num_epochs + 1)
        avg_values = []

        for epoch in range(num_epochs):
            avg_values.append(stats_data['avg'][epoch])

        # Convert lists to arrays
        avg_values = np.array(avg_values)

        # Plot avg values for each direction
        ax.plot(epochs, avg_values, color=color_map(0.6), linestyle='-', label=f'{label} {direction}', marker=marker_style[0], linewidth=4)

        # Set x and y axis labels
        ax.set_xlabel('Epoch', fontsize=20)
        ax.set_ylabel('Projection Length', fontsize=20)

        # Use log scale for better visualization of small changes
        ax.set_yscale('log')

        # Format y-axis labels with 10^x format
        ax.yaxis.set_major_formatter(LogFormatterExponent(base=10))

        # Ensure the ticks themselves are displayed as regular numbers
        ax.yaxis.set_minor_formatter(ScalarFormatter())
        ax.yaxis.set_major_formatter(ScalarFormatter())

    fig, axes = plt.subplots(3, 4, figsize=(36, 18))  # Adjust the layout to (3, 4)

    # Color maps for the different directions
    direction_color_maps = [plt.cm.Blues, plt.cm.Reds, plt.cm.Greens, plt.cm.Purples]
    direction_labels = ['x_plus', 'x_minus', 'b_k', 'x_f']

    # Plot W_K on the first row (axes[0])
    plot_stats(axes[0, 0], stats_per_matrix['W_K']['x_plus'], 'x_plus', direction_color_maps[0], ['o', 'o', 'o'], 'W_K')
    plot_stats(axes[0, 1], stats_per_matrix['W_K']['x_minus'], 'x_minus', direction_color_maps[1], ['o', 'o', 'o'], 'W_K')
    plot_stats(axes[0, 2], stats_per_matrix['W_K']['b_k'], 'b_k', direction_color_maps[2], ['o', 'o', 'o'], 'W_K')
    plot_stats(axes[0, 3], stats_per_matrix['W_K']['xf'], 'xf', direction_color_maps[3], ['o', 'o', 'o'], 'W_K')
    axes[0, 0].set_title("W_K on x^+", fontsize=25)
    axes[0, 0].legend(handles=[
        plt.Line2D([0], [0], color=cmap(0.6), lw=3, label=label) for cmap, label in zip(direction_color_maps, direction_labels)
    ])
    axes[0, 1].set_title("W_K on x^-", fontsize=25)
    axes[0, 2].set_title("W_K on b_k", fontsize=25)
    axes[0, 3].set_title("W_K on x_f", fontsize=25)

    # Plot W_Q on the second row (axes[1])
    plot_stats(axes[1, 0], stats_per_matrix['W_Q']['x_plus'], 'x_plus', direction_color_maps[0], ['s', 's', 's'], 'W_Q')
    plot_stats(axes[1, 1], stats_per_matrix['W_Q']['x_minus'], 'x_minus', direction_color_maps[1], ['s', 's', 's'], 'W_Q')
    plot_stats(axes[1, 2], stats_per_matrix['W_Q']['b_k'], 'b_k', direction_color_maps[2], ['s', 's', 's'], 'W_Q')
    plot_stats(axes[1, 3], stats_per_matrix['W_Q']['xf'], 'xf', direction_color_maps[3], ['s', 's', 's'], 'W_Q')
    axes[1, 0].set_title("W_Q on x^+", fontsize=25)
    axes[1, 1].set_title("W_Q on x^-", fontsize=25)
    axes[1, 2].set_title("W_Q on b_k", fontsize=25)
    axes[1, 3].set_title("W_Q on x_f", fontsize=25)

    # Plot W_O on the third row (axes[2])
    plot_stats(axes[2, 0], stats_per_matrix['W_O']['x_plus'], 'x_plus', direction_color_maps[0], ['o', 'o', 'o'], 'W_O')
    plot_stats(axes[2, 1], stats_per_matrix['W_O']['x_minus'], 'x_minus', direction_color_maps[1], ['o', 'o', 'o'], 'W_O')
    plot_stats(axes[2, 2], stats_per_matrix['W_O']['b_k'], 'b_k', direction_color_maps[2], ['o', 'o', 'o'], 'W_O')
    plot_stats(axes[2, 3], stats_per_matrix['W_O']['xf'], 'xf', direction_color_maps[3], ['o', 'o', 'o'], 'W_O')
    axes[2, 0].set_title("W_O on x^+", fontsize=25)
    axes[2, 1].set_title("W_O on x^-", fontsize=25)
    axes[2, 2].set_title("W_O on b_k", fontsize=25)
    axes[2, 3].set_title("W_O on x_f", fontsize=25)

    plt.tight_layout(rect=[0, 0, 1, 1])

    create_dir_if_not_exists('Figures')
    filename = f'Figures/Kb_log_w2v_onehead_projection_statistics_u{u}_b{b_label}_noise{sigma_p}_d{d}_K{K}_J{J_tr}_L{L}_lr{learning_rate}_bs{batch_size}_epochs{num_epochs}_gamma{gamma}_wd{weight_decay}.jpg'
    plt.savefig(filename)
    plt.show()

def plot_loss_proj_w2v_onehead_log_Kb(training_losses, ICL_zero_one_losses, stats_per_matrix, u, b_label, sigma_p, d, K, J_tr, L, learning_rate, batch_size, num_epochs, gamma, weight_decay, OOD, repeat):
    def plot_stats(ax, stats_data, direction, color_map, marker_style, label):
        epochs = np.arange(1, num_epochs + 1)
        avg_values = []

        for epoch in range(num_epochs):
            avg_values.append(stats_data['avg'][epoch])


        # For the non-b directions, plot avg, min, and max
        avg_values = np.array(avg_values)
        if label == 'W_O':
            ax.plot(epochs, avg_values, color=color_map(0.6), linestyle='-', label=f'{label} {direction}', marker=marker_style[0], linewidth=4)
        else:
            ax.plot(epochs, avg_values, color=color_map(0.6), linestyle='-', label=f'{label}', marker=marker_style[0], linewidth=4)

        ax.set_xlabel('Epoch', fontsize=25)
        ax.set_ylabel('Projection Length', fontsize=25)

    fig, axes = plt.subplots(1, 4, figsize=(32, 6))

    axes[0].plot(training_losses, label='Train Loss per batch', linewidth=4)
    axes[0].plot(ICL_zero_one_losses, label='ICL 0-1 Loss', linewidth=4)
    axes[0].set_xlabel('Epoch', fontsize=25)
    axes[0].set_ylabel('Loss', fontsize=25)
    axes[0].set_title(f'Training and Test Loss', fontsize=30)
    axes[0].legend(fontsize=25)
    axes[0].tick_params(axis='both', which='major', labelsize=25)
    axes[0].grid()

    # Color maps for the different directions
    direction_color_maps = [plt.cm.Blues, plt.cm.Reds, plt.cm.Greens, plt.cm.Purples]

    # Plot W_K and W_Q on b_k
    plot_stats(axes[1], stats_per_matrix['W_K']['b_k'], 'b_k', direction_color_maps[2], ['o', 'o', 'o'], 'W_K')
    plot_stats(axes[1], stats_per_matrix['W_Q']['b_k'], 'b_k', direction_color_maps[0], ['s', 's', 's'], 'W_Q')
    axes[1].legend(fontsize=25)
    axes[1].set_title("W_K/Q Projections on b", fontsize=30)
    axes[1].tick_params(axis='both', which='major', labelsize=25)
    axes[1].grid()

    # Plot W_K and W_Q on xf
    plot_stats(axes[2], stats_per_matrix['W_K']['xf'], 'xf', direction_color_maps[1], ['o', 'o', 'o'], 'W_K')
    plot_stats(axes[2], stats_per_matrix['W_Q']['xf'], 'xf', direction_color_maps[3], ['s', 's', 's'], 'W_Q')
    axes[2].legend(fontsize=25)
    axes[2].set_title("W_K/Q Projections on a", fontsize=30)
    axes[2].tick_params(axis='both', which='major', labelsize=25)
    axes[2].grid()


    # Plot W_K and W_Q on b_k
    plot_stats(axes[3], stats_per_matrix['W_O']['b_k'], 'b_k', direction_color_maps[2], ['o', 'o', 'o'], 'W_O')
    plot_stats(axes[3], stats_per_matrix['W_O']['xf'], 'xf', direction_color_maps[1], ['o', 'o', 'o'], 'W_O')
    axes[3].legend(fontsize=25)
    axes[3].set_title("W_O Projections", fontsize=30)
    axes[3].tick_params(axis='both', which='major', labelsize=25)
    axes[3].grid()

    fig.tight_layout()

    create_dir_if_not_exists('Figures')
    filename = f'Figures/Kb_log_w2v_onehead_projection_statistics_u{u}_b{b_label}_noise{sigma_p}_d{d}_K{K}_J{J_tr}_L{L}_lr{learning_rate}_bs{batch_size}_epochs{num_epochs}_gamma{gamma}_wd{weight_decay}-{OOD}-{repeat}.jpg'
    plt.savefig(filename)
    plt.show()

def plot_loss_proj_w2v_onehead_log_Kb_std(train_loss_mean, train_loss_std, test_loss_mean, test_loss_std, recorded_matrices_mean, recorded_matrices_std, u, b_label, sigma_p, d, K, J_tr, L, learning_rate, batch_size, num_epochs, gamma, weight_decay, OOD, repeat):
    def plot_stats(ax, stats_data_mean, stats_data_std, direction, color_map, marker_style, label):
        epochs = np.arange(1, num_epochs + 1)
        avg_values_mean = []
        avg_values_std = []
        for epoch in range(num_epochs):
            avg_values_mean.append(stats_data_mean['avg'][epoch])
            avg_values_std.append(stats_data_std['avg'][epoch])


        # For the non-b directions, plot avg, min, and max
        avg_values_mean = np.array(avg_values_mean)


        ax.plot(epochs, avg_values_mean, color=color_map(0.6), linestyle='-', label=f'{label}', marker=marker_style[0], linewidth=4)
        ax.fill_between(np.arange(num_epochs), avg_values_mean- avg_values_std, avg_values_mean + avg_values_std,
                        color=color_map(0.6), alpha=0.2)
        ax.set_xlabel('Epoch', fontsize=25)
        ax.set_ylabel('Projection Length', fontsize=25)

    fig, axes = plt.subplots(1, 4, figsize=(24, 6))

    axes[0].plot(train_loss_mean, label='Train Loss', linewidth=4)
    axes[0].fill_between(np.arange(num_epochs), train_loss_mean- train_loss_std, train_loss_mean + train_loss_std,
                        color='tab:blue', alpha=0.2)
    axes[0].plot(test_loss_mean, label='Test Loss', linewidth=4)
    axes[0].fill_between(np.arange(num_epochs), test_loss_mean- test_loss_std, test_loss_mean + test_loss_std,
                        color='tab:orange', alpha=0.2)
    axes[0].set_xlabel('Epoch', fontsize=25)
    axes[0].set_ylabel('Loss', fontsize=25)
    axes[0].set_title(f'Training and Test Loss', fontsize=30)
    axes[0].legend(fontsize=25)
    axes[0].tick_params(axis='both', which='major', labelsize=25)
    axes[0].grid()

    # Color maps for the different directions
    direction_color_maps = [plt.cm.Blues, plt.cm.Reds, plt.cm.Greens, plt.cm.Purples]

    # Plot W_K and W_Q on b_k
    plot_stats(axes[1], recorded_matrices_mean['W_K']['b_k'], recorded_matrices_std['W_K']['b_k'], 'b_k', direction_color_maps[2], ['o', 'o', 'o'], 'W_K')
    plot_stats(axes[1], recorded_matrices_mean['W_Q']['b_k'], recorded_matrices_std['W_Q']['b_k'], 'b_k', direction_color_maps[0], ['s', 's', 's'], 'W_Q')
    axes[1].legend(fontsize=25)
    axes[1].set_title("W_K/Q Projections on b", fontsize=30)
    axes[1].tick_params(axis='both', which='major', labelsize=25)
    axes[1].grid()

    # Plot W_K and W_Q on xf
    plot_stats(axes[2], recorded_matrices_mean['W_K']['xf'], recorded_matrices_std['W_K']['xf'], 'xf', direction_color_maps[1], ['o', 'o', 'o'], 'W_K')
    plot_stats(axes[2], recorded_matrices_mean['W_Q']['xf'], recorded_matrices_std['W_Q']['xf'], 'xf', direction_color_maps[3], ['s', 's', 's'], 'W_Q')
    axes[2].legend(fontsize=25)
    axes[2].set_title("W_K/Q Projections on a", fontsize=30)
    axes[2].tick_params(axis='both', which='major', labelsize=25)
    axes[2].grid()


    # Plot W_K and W_Q on b_k
    plot_stats(axes[3], recorded_matrices_mean['W_O']['b_k'], recorded_matrices_std['W_O']['b_k'], 'b_k', direction_color_maps[2], ['o', 'o', 'o'], 'W_O')
    plot_stats(axes[3], recorded_matrices_mean['W_O']['xf'], recorded_matrices_std['W_O']['xf'], 'xf', direction_color_maps[1], ['o', 'o', 'o'], 'W_O')
    axes[3].legend(fontsize=25)
    axes[3].set_title("W_O Projections", fontsize=30)
    axes[3].tick_params(axis='both', which='major', labelsize=25)
    axes[3].grid()

    fig.tight_layout()

    create_dir_if_not_exists('Figures')
    filename = f'Figures/One_sigma_error_Kb_log_w2v_onehead_projection_statistics_u{u}_b{b_label}_noise{sigma_p}_d{d}_K{K}_J{J_tr}_L{L}_lr{learning_rate}_bs{batch_size}_epochs{num_epochs}_gamma{gamma}_wd{weight_decay}-{OOD}-{repeat}.jpg'
    plt.savefig(filename)
    plt.show()
    
def plot_loss_generation_w2v_onehead_Kb(training_losses, ICL_zero_one_losses, u, b_label, sigma_p, d, K, J_tr, L, learning_rate, batch_size, num_epochs, gamma, weight_decay):
    fig, axes = plt.subplots(2, 1, figsize=(8, 8))

    # Plot Training Loss
    axes[0].plot(training_losses, marker='x', color='blue', label='Training Loss', linewidth=4)
    axes[0].set_xlabel('Epoch', fontsize=20)
    axes[0].set_ylabel('Training Loss', fontsize=20)
    axes[0].set_title('Training Loss over Epochs', fontsize=25)
    axes[0].grid(True)

    # Plot ICL 0-1 Loss
    axes[1].plot(ICL_zero_one_losses, marker='o', color='purple', label='ICL 0-1 Loss', linewidth=4)
    axes[1].set_xlabel('Epoch', fontsize=20)
    axes[1].set_ylabel('ICL 0-1 Loss', fontsize=20)
    axes[1].set_title('ICL 0-1 Loss over Epochs', fontsize=25)
    axes[1].grid(True)

    plt.tight_layout()

    create_dir_if_not_exists('Figures')
    filename = f'Figures/Kb_w2v_loss_u{u}_b{b_label}_noise{sigma_p}_d{d}_K{K}_J{J_tr}_L{L}_lr{learning_rate}_bs{batch_size}_epochs{num_epochs}_gamma{gamma}_wd{weight_decay}.jpg'
    plt.savefig(filename)
    plt.show()
    plt.close()

def plot_attention_maps_w2v_onehead_Kb(attention_maps, u, b_label, sigma_p, d, K, J_tr, L, learning_rate, batch_size, num_epochs, gamma, weight_decay):
    fig, axes = plt.subplots(2, 1, figsize=(14, 10))

    # Define color maps for attention intensity
    cmap = plt.cm.Blues

    # Function to plot attention maps
    def plot_attention_map(ax, attn_maps, cmap, title):
        for idx, attn_map in enumerate(attn_maps):
            attn_map = torch.tensor(attn_map).cpu().numpy()
            ax.imshow(attn_map, cmap=cmap, alpha=0.5)
            # Set the ticks to be every 5th element, you can adjust this number based on your map size
            ax.set_xticks(range(0, attn_map.shape[1], 5))
            ax.set_yticks(range(0, attn_map.shape[0], 5))
        ax.set_title(title, fontsize=25)
        ax.set_xlabel('Keys', fontsize=20)
        ax.set_ylabel('Queries', fontsize=20)

    # Plot Initial Attention Maps for Head 0
    plot_attention_map(axes[0, 0], attention_maps[0], cmap, "Initial Head 0 Attention Map")

    # Plot Final Attention Map for Head 0
    plot_attention_map(axes[1, 0], attention_maps[-1], cmap, "Final Head 0 Attention Map")

    # Add color bars for final maps
    def add_color_bar(fig, cmap, label, cax):
        sm = plt.cm.ScalarMappable(cmap=cmap, norm=plt.Normalize(vmin=0, vmax=1))
        cbar = fig.colorbar(sm, cax=cax)
        cbar.set_label(label, rotation=270, labelpad=10)

    cbar_ax = fig.add_axes([0.92, 0.55, 0.02, 0.35])
    add_color_bar(fig, cmap, 'Attention Intensity', cbar_ax)

    plt.tight_layout(rect=[0, 0, 0.9, 1])
    filename = f'Figures/Kb_w2v_attention_maps_u{u}_b{b_label}_noise{sigma_p}_d{d}_K{K}_J{J_tr}_L{L}_lr{learning_rate}_bs{batch_size}_epochs{num_epochs}_gamma{gamma}_wd{weight_decay}.jpg'
    plt.savefig(filename)
    plt.show()

def plot_gradient_statistics_w2v_onehead_log_Kb(gradient_info, u, b_label, sigma_p, d, K, J_tr, L, learning_rate, batch_size, num_epochs, gamma, weight_decay):
    fig, axes = plt.subplots(2, 1, figsize=(8, 8))  # Create two subplots
    epochs = np.arange(1, num_epochs + 1)

    param_names = ['W_K', 'W_Q', 'W_O']
    color_maps = [plt.cm.Blues, plt.cm.Reds, plt.cm.Greens]
    marker_styles = ['o', 's', 'x']

    # Plot W_K and W_Q in the first subplot [0]
    for i, param in enumerate(param_names[:2]):  # W_K and W_Q
        axes[0].plot(epochs, gradient_info[param], color=color_maps[i](0.6), 
                     linestyle='-', marker=marker_styles[i], label=param)

    axes[0].set_title("Gradients for W_K and W_Q", fontsize=25)
    axes[0].set_ylabel('Gradient Norm (log scale)', fontsize=20)
    axes[0].set_yscale('log')  # Use logarithmic scale for the y-axis
    axes[0].set_xlabel('Epoch', fontsize=20)

    # Set legend in the first subplot
    handles, labels = axes[0].get_legend_handles_labels()
    unique_labels = {label: handle for handle, label in zip(handles, labels)}
    axes[0].legend(unique_labels.values(), unique_labels.keys())

    # Plot W_O in the second subplot [1]
    axes[1].plot(epochs, gradient_info['W_O'], color=color_maps[2](0.6), 
                 linestyle='-', marker=marker_styles[2], label='W_O', linewidth=4)

    axes[1].set_title("Gradient for W_O", fontsize=25)
    axes[1].set_ylabel('Gradient Norm (log scale)', fontsize=20)
    axes[1].set_yscale('log')  # Logarithmic scale for the y-axis
    axes[1].set_xlabel('Epoch', fontsize=20)

    # Customizing the y-axis: scale large values differently
    axes[1].set_ylim([1e-4, gradient_info['W_O'][0]])  # Set y-axis limits for better visibility
    axes[1].set_yticks([1e-4, 1e-3, 1e-2, 1e-1, 1, gradient_info['W_O'][0]], fontsize=10)  # Customize y-axis ticks
    axes[1].get_yaxis().set_major_formatter(plt.ScalarFormatter())  # Use plain formatting

    plt.tight_layout(rect=[0, 0, 0.9, 1])  # Adjust layout for better spacing

    # Save the figure
    create_dir_if_not_exists('Figures')
    filename = f'Figures/Kb_log_gradient_w2v_statistics_u{u}_b{b_label}_noise{sigma_p}_d{d}_K{K}_J{J_tr}_L{L}_lr{learning_rate}_bs{batch_size}_epochs{num_epochs}_gamma{gamma}_wd{weight_decay}.jpg'
    plt.savefig(filename)
    plt.show()

def plot_gradient_statistics_w2v_onehead_Kb(gradient_info, u, b_label, sigma_p, d, K, J_tr, L, learning_rate, batch_size, num_epochs, gamma, weight_decay):
    fig, axes = plt.subplots(2, 1, figsize=(8, 8))  # Create two subplots
    epochs = np.arange(1, num_epochs + 1)

    param_names = ['W_K', 'W_Q', 'W_O']
    color_maps = [plt.cm.Blues, plt.cm.Reds, plt.cm.Greens]
    marker_styles = ['o', 's', 'x']

    # Plot W_K and W_Q in the first subplot [0]
    for i, param in enumerate(param_names[:2]):  # W_K and W_Q
        axes[0].plot(epochs, gradient_info[param], color=color_maps[i](0.6), 
                     linestyle='-', marker=marker_styles[i], label=param)

    axes[0].set_title("Gradients for W_K and W_Q", fontsize=25)
    axes[0].set_ylabel('Gradient Norm', fontsize=20)
    axes[0].set_xlabel('Epoch', fontsize=20)

    # Set legend in the first subplot
    handles, labels = axes[0].get_legend_handles_labels()
    unique_labels = {label: handle for handle, label in zip(handles, labels)}
    axes[0].legend(unique_labels.values(), unique_labels.keys())

    # Plot W_O in the second subplot [1]
    axes[1].plot(epochs, gradient_info['W_O'], color=color_maps[2](0.6), 
                 linestyle='-', marker=marker_styles[2], label='W_O', linewidth=4)

    axes[1].set_title("Gradient for W_O", fontsize=25)
    axes[1].set_ylabel('Gradient Norm', fontsize=20)
    axes[1].set_xlabel('Epoch', fontsize=20)

    # Customizing the y-axis: scale large values differently
    axes[1].set_ylim([1e-4, gradient_info['W_O'][0]])  # Set y-axis limits for better visibility
    axes[1].set_yticks([1e-4, 1e-3, 1e-2, 1e-1, 1, gradient_info['W_O'][0]], fontsize=18)  # Customize y-axis ticks
    axes[1].get_yaxis().set_major_formatter(plt.ScalarFormatter())  # Use plain formatting

    plt.tight_layout(rect=[0, 0, 0.9, 1])  # Adjust layout for better spacing

    # Save the figure
    create_dir_if_not_exists('Figures')
    filename = f'Figures/Kb_gradient_w2v_statistics_u{u}_b{b_label}_noise{sigma_p}_d{d}_K{K}_J{J_tr}_L{L}_lr{learning_rate}_bs{batch_size}_epochs{num_epochs}_gamma{gamma}_wd{weight_decay}.jpg'
    plt.savefig(filename)
    plt.show()

def print_epoch_stats_w2v_onehead_Kb(current_epoch, stats_per_matrix, num_epochs, training_loss, ICL_zero_one_accuracy, gradient_info):
    print(f"Epoch [{current_epoch}/{num_epochs}], Training Loss: {training_loss:.4f}")
    print(f'Test ICL Accuracy: {ICL_zero_one_accuracy * 100:.2f}%')

    # Print Projection Lengths for all matrices (avg, min, max for x_plus, x_minus, xf; single value for b)
    print("\nProjection Lengths:")
    for matrix, directions_stats in stats_per_matrix.items():
        print(f"{matrix} Projections:")
        for direction, stats in directions_stats.items():
            print(f"  {direction}: Avg = {stats['avg']:.4f}, Min = {stats['min']:.4f}, Max = {stats['max']:.4f}")

    # Print Gradient Norms
    print("\nGradient Norms:")
    for matrix, gradient_norms in gradient_info.items():
        print(f"  {matrix}: {gradient_norms[-1]:.4f}")

def record_memory_lengths_over_epochs_w2v_onehead_Kb(directions, model, recorded_matrices, gradient_info):
    # Initialize recorded_matrices structure if it's empty
    if not recorded_matrices:
        recorded_matrices = {
            'W_K': {dir: {'avg': [], 'min': [], 'max': []} for dir in directions.keys()},
            'W_Q': {dir: {'avg': [], 'min': [], 'max': []} for dir in directions.keys()},
            'W_O': {dir: {'avg': [], 'min': [], 'max': []} for dir in directions.keys()}
        }

    # Initialize stats_per_matrix for each direction (used temporarily during each epoch)
    stats_per_matrix = {
        key: {direction: {'avg': 0, 'min': float('inf'), 'max': float('-inf')}
              for direction in directions.keys()}
        for key in recorded_matrices.keys()
    }

    # Loop over model parameters to compute projections for each matrix
    for name, W_matrix in model.named_parameters():
        key = name.split('.')[0]  # Get the key (e.g., 'W_K', 'W_Q', or 'W_O')

        # Store projection lengths for each direction
        proj_lengths = {direction: [] for direction in directions.keys()}
        # Loop over each direction and compute projection lengths and cosine similarities
        for k in range(len(directions['xf'])):
            # Compute projection lengths for all directions
            for direction in directions.keys():
                projection = torch.matmul(W_matrix, directions[direction][k])
                proj_length = torch.norm(projection, p=2).item()
                proj_lengths[direction].append(proj_length)

        # Store average, min, max projection lengths for each direction
        for direction in directions.keys():
            avg_proj_length = np.mean(proj_lengths[direction])
            min_proj_length = np.min(proj_lengths[direction])
            max_proj_length = np.max(proj_lengths[direction])
            stats_per_matrix[key][direction]['avg'] = avg_proj_length
            stats_per_matrix[key][direction]['min'] = min_proj_length
            stats_per_matrix[key][direction]['max'] = max_proj_length

        # Append projection lengths for all directions in this epoch to recorded_matrices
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

def record_directions_w2v_onehead_Kb(U, K, d):
    directions = {
        'x_plus': [],
        'x_minus':[],
        'b_k': [],
        'xf': []
    }

    U_new = torch.zeros(d, 5*K)

    for k in range(K):
        xf_k =  - U[:, k] # -a_k
        b_k = U[:, k+K]
        x_plus_k = U[:, k] + b_k
        x_minus_k = U[:, k] - b_k

        x_plus_k = x_plus_k / torch.norm(x_plus_k, p=2)
        x_minus_k = x_minus_k / torch.norm(x_minus_k, p=2)
        xf_k = xf_k / torch.norm(xf_k, p=2)
        b_k = b_k / torch.norm(b_k, p=2)

        U_new[:, 5*k] = x_minus_k
        U_new[:, 5*k + 1] = x_plus_k
        U_new[:, 5*k + 2] = xf_k
        U_new[:, 5*k + 3] = -b_k
        U_new[:, 5*k + 4] = b_k

        directions['x_plus'].append(x_plus_k)
        directions['x_minus'].append(x_minus_k)
        directions['xf'].append(xf_k)
        directions['b_k'].append(b_k)

    return directions, U_new

# Code for W2V - QA train - pair test - one sigma error
############################################################

def plot_one_sigmaerr_loss_coefficients_dynamics(
    train_loss_mean, train_loss_std, test_loss_mean, test_loss_std,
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

    fig, axes = plt.subplots(1, 4, figsize=(24, 6))

    # Plot Training and Test Losses in one plot
    axes[0].plot(train_loss_mean, label='Train Loss', linewidth=4)
    axes[0].fill_between(np.arange(num_epochs), train_loss_mean - train_loss_std, train_loss_mean + train_loss_std,
                         color='tab:blue', alpha=0.2)
    axes[0].plot(test_loss_mean, label='Test Loss', linewidth=4)
    axes[0].fill_between(np.arange(num_epochs), test_loss_mean - test_loss_std, test_loss_mean + test_loss_std,
                         color='tab:orange', alpha=0.2)
    axes[0].set_xlabel('Epoch', fontsize=25)
    axes[0].set_ylabel('Loss', fontsize=25)
    axes[0].set_title(f'Training and Test Loss', fontsize=30)
    axes[0].legend(fontsize=25)
    axes[0].tick_params(axis='both', which='major', labelsize=25)
    axes[0].grid()

    # Color maps for different directions
    direction_color_maps = [plt.cm.Blues, plt.cm.Reds, plt.cm.Greens, plt.cm.Purples]

    # Plot Projections for 'W_K' and 'W_Q' on b_k
    plot_stats(axes[1], recorded_matrices_mean['W_K']['b_k'], recorded_matrices_std['W_K']['b_k'], 'b_k', direction_color_maps[2], ['o', 'o', 'o'], 'W_K')
    plot_stats(axes[1], recorded_matrices_mean['W_Q']['b_k'], recorded_matrices_std['W_Q']['b_k'], 'b_k', direction_color_maps[0], ['s', 's', 's'], 'W_Q')
    axes[1].legend(fontsize=25)
    axes[1].set_title("W_K/Q Projections on b_k", fontsize=30)
    axes[1].tick_params(axis='both', which='major', labelsize=25)
    axes[1].grid()

    # Plot Projections for 'W_K' and 'W_Q' on xf
    plot_stats(axes[2], recorded_matrices_mean['W_K']['xf'], recorded_matrices_std['W_K']['xf'], 'xf', direction_color_maps[1], ['o', 'o', 'o'], 'W_K')
    plot_stats(axes[2], recorded_matrices_mean['W_Q']['xf'], recorded_matrices_std['W_Q']['xf'], 'xf', direction_color_maps[3], ['s', 's', 's'], 'W_Q')
    axes[2].legend(fontsize=25)
    axes[2].set_title("W_K/Q Projections on xf", fontsize=30)
    axes[2].tick_params(axis='both', which='major', labelsize=25)
    axes[2].grid()

    # Plot Projections for 'W_O' on b_k and xf
    plot_stats(axes[3], recorded_matrices_mean['W_O']['b_k'], recorded_matrices_std['W_O']['b_k'], 'b_k', direction_color_maps[2], ['o', 'o', 'o'], 'b_k')
    plot_stats(axes[3], recorded_matrices_mean['W_O']['xf'], recorded_matrices_std['W_O']['xf'], 'xf', direction_color_maps[1], ['o', 'o', 'o'], 'xf')
    axes[3].legend(fontsize=25)
    axes[3].set_title("W_O Projections", fontsize=30)
    axes[3].tick_params(axis='both', which='major', labelsize=25)
    axes[3].grid()

    fig.tight_layout()

    create_dir_if_not_exists('Figures')
    filename = f'Figures/One_sigma_error_Kb_log_w2v_onehead_projection_statistics_u{u}_b{b_label}_noise{sigma_p}_d{d}_K{K}_J{J_tr}_L{L}_lr{learning_rate}_bs{batch_size}_epochs{num_epochs}_gamma{gamma}_wd{weight_decay}-q{q}-qO{q_O}-sigma0{sigma_0}-sigma1{sigma_1}-M{M}-{OOD}-{repeat}.jpg'
    plt.savefig(filename)
    plt.show()


# Code for W2V - QA train - pair test - one sigma error - y = a +/- b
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

    # Create a figure with 1 row and 4 columns for the plots (reduced from 5 to 4)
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

    # Plot Test Loss in the second plot
    axes[1].plot(test_loss_mean, label='Test Loss', linewidth=4, color='tab:red') 
    axes[1].fill_between(np.arange(num_epochs), test_loss_mean - test_loss_std, test_loss_mean + test_loss_std,
                         color='tab:red', alpha=0.2) 
    axes[1].set_xlabel('Epoch', fontsize=25)
    axes[1].set_ylabel('Loss', fontsize=25)
    axes[1].set_title('Test Loss', fontsize=30)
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
    filename = f'Figures/sigma_error_Kb_w2v_proj_u{u}_b{b_label}_noise{sigma_p}_d{d}_K{K}_J{J_tr}_L{L}_lr{learning_rate}_bs{batch_size}_ep{num_epochs}_gamma{gamma}_wd{weight_decay}_q{q}_qO{q_O}_s0{sigma_0}_s1{sigma_1}_M{M}_{OOD}_{repeat}.jpg'
    plt.savefig(filename)
    plt.show()

def print_epoch_stats_w2v_onehead_Kb_ycontaina(current_epoch, stats_per_matrix, num_epochs, training_loss, ICL_zero_one_accuracy, gradient_info):
    print(f"Epoch [{current_epoch}/{num_epochs}], Training Loss: {training_loss:.4f}")
    print(f'Test ICL Accuracy: {ICL_zero_one_accuracy * 100:.2f}%')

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
