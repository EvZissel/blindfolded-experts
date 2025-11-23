# Python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.ndimage import gaussian_filter1d

plt.rcParams.update({'font.size': 23})
plt.rcParams["font.family"] = "serif"
plt.rcParams["font.serif"] = ["Times New Roman"] + plt.rcParams["font.serif"]

# File path
save_path = './plots/'
test_train = "Train"  # Change to "test" for test data or "loss" for loss data
maze_heist = "Maze"  # Change to "maze" for maze data
file = 'maze_plot_loss.csv' # Change file path accordingly - taken from the sweep over seeds of wandb. you need to erase the duplicates of the step, min, max, of the epoch from the CSV
"""
example of column names of the csv:
need to erase <EXPR name> - _step	<EXPR name> - _step__MIN	<EXPR name> - _step__MAX  for every experiment.
we ran 10 seeds for each experiment, so there are 10 duplicates of each step value with different min and max values.
"""
# Read CSV skipping header and limiting rows (rows 1 to 41)
df = pd.read_csv(file, header=None)
data = df.iloc[1:42].reset_index(drop=True)

# Define seed column indices for each group
seed_indices = {
    'blindfold': [1, 4, 7, 10, 13, 16, 19, 22, 25, 28],
    'expert1': [31, 34, 37, 40, 43, 46, 49, 52, 55, 58],
    # 'expert2': [61, 64, 67, 70, 73, 76, 79, 82, 85, 88]
}

# Get steps
steps = data.iloc[:, 0].astype(int).values

def process_group(indices):
    """Apply EWM smoothing to each seed series and return its mean and std."""
    curves = []
    for idx in indices:
        # Convert series to float and apply EWM smoothing
        curve = data.iloc[:, idx].astype(float).ewm(alpha=0.2).mean().values
        curves.append(curve.reshape(-1, 1))
    # Stack columns and compute mean and std across seeds (axis=1)
    all_curves = np.concatenate(curves, axis=1)
    mean_curve = all_curves.mean(axis=1)
    std_curve = all_curves.std(axis=1)
    return mean_curve, std_curve

mean_expert1, std_expert1 = process_group(seed_indices['expert1'])
mean_blindfold, std_blindfold = process_group(seed_indices['blindfold'])
# mean_expert2, std_expert2 = process_group(seed_indices['expert2'])
#print the mean and std
print("Mean Expert1:", mean_expert1[-1])
print("Std Expert1:", std_expert1[-1])
print("Mean Blindfold:", mean_blindfold[-1])
print("Std Blindfold:", std_blindfold[-1])
# Smooth the standard deviations using gaussian_filter1d
std_expert1_smoothed = gaussian_filter1d(std_expert1, sigma=1)
std_blindfold_smoothed = gaussian_filter1d(std_blindfold, sigma=1)
# std_expert2_smoothed = gaussian_filter1d(std_expert2, sigma=1)

# Define plot colors and labels
color_expert = "C2"
color_blindfold = "C1"
color_expert_ext = "C3"

plt.figure()
plt.plot(steps, mean_expert1, color=color_expert, label=fr"{test_train}-$\pi_{{BC}}$")
plt.fill_between(steps, mean_expert1 - std_expert1_smoothed, mean_expert1 + std_expert1_smoothed,
                 color=color_expert, alpha=0.2)

# plt.plot(steps, mean_expert2, color=color_expert_ext, label=r"Test-$\pi_{BC-ext}$")
# plt.fill_between(steps, mean_expert2 - std_expert2_smoothed, mean_expert2 + std_expert2_smoothed,
#                  color=color_expert_ext, alpha=0.2)

plt.plot(steps, mean_blindfold, color=color_blindfold, label=fr"{test_train}-$\pi_{{BF-BC}}$")
plt.fill_between(steps, mean_blindfold - std_blindfold_smoothed, mean_blindfold + std_blindfold_smoothed,
                 color=color_blindfold, alpha=0.2)

plt.legend(loc='lower right', prop={'size': 16}, framealpha=0.4)
plt.ylabel("Score", fontsize=16)
plt.xlabel("Epochs", fontsize=16)
plt.xticks(fontsize=14)
plt.yticks(fontsize=14)
plt.tight_layout()
plt.title(f"Procgen {maze_heist[0].upper() + maze_heist[1:]} {test_train.capitalize()} Results", fontsize=16)
plt.grid(True, linestyle='--', alpha=0.5)
plt.savefig(f'{save_path}/{test_train}_rubattal_{maze_heist}.pdf', format='pdf', dpi=300)
plt.show()

print("done")