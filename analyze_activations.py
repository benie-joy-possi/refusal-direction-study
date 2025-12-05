import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
import seaborn as sns

# Load the data
print("Loading activation data...")
refusal_acts = np.load('results/refusal_activations.npy')
normal_acts = np.load('results/normal_activations.npy')

# Basic statistics
print(f"Refusal activations shape: {refusal_acts.shape}")
print(f"Normal activations shape: {normal_acts.shape}")
print(f"Mean activation (refusal): {np.mean(refusal_acts):.4f}")
print(f"Mean activation (normal): {np.mean(normal_acts):.4f}")

# Find most different neurons
mean_diff = np.mean(refusal_acts, axis=0) - np.mean(normal_acts, axis=0)
top_neurons = np.argsort(np.abs(mean_diff))[-10:][::-1]
print("\nTop 10 most different neurons:")
for i, idx in enumerate(top_neurons):
    print(f"Neuron {idx}: diff = {mean_diff[idx]:.4f}")

# Normalize for visualization
print("\nNormalizing activations for better visualization...")
scaler = StandardScaler()
refusal_norm = scaler.fit_transform(refusal_acts)
normal_norm = scaler.transform(normal_acts)

# Create visualizations
print("Generating visualizations...")
plt.figure(figsize=(18, 6))

# 1. Plot normalized mean activations
plt.subplot(1, 3, 1)
sns.kdeplot(np.mean(refusal_norm, axis=0), label='Refusal', fill=True, alpha=0.5)
sns.kdeplot(np.mean(normal_norm, axis=0), label='Normal', fill=True, alpha=0.5)
plt.title('Distribution of Normalized Mean Activations')
plt.xlabel('Normalized Activation Value')
plt.legend()

# 2. Plot differences with enhanced visualization
plt.subplot(1, 3, 2)
plt.scatter(range(len(mean_diff)), mean_diff, alpha=0.6, 
            c=np.abs(mean_diff), cmap='viridis')
plt.colorbar(label='Absolute Difference')
plt.title('Activation Differences by Neuron')
plt.xlabel('Neuron Index')
plt.ylabel('Difference (Refusal - Normal)')

# 3. Top 10 most different neurons
plt.subplot(1, 3, 3)
top_indices = top_neurons
plt.bar(range(10), mean_diff[top_indices], 
        tick_label=[f'Neuron {i}' for i in top_indices])
plt.xticks(rotation=45, ha='right')
plt.title('Top 10 Most Different Neurons')

plt.tight_layout()
output_path = 'results/enhanced_activation_analysis.png'
plt.savefig(output_path, dpi=150, bbox_inches='tight')
plt.close()

print(f"\nAnalysis complete! Results saved to {output_path}")