import numpy as np
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
import os
from typing import Dict, Any
import json

class ActivationAnalyzer:
    def __init__(self, output_dir: str = "results"):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
    
    def plot_activation_differences(self, refusal_acts: np.ndarray, normal_acts: np.ndarray):
        """Plot mean activation differences between refusal and normal prompts."""
        mean_refusal = np.mean(refusal_acts, axis=0)
        mean_normal = np.mean(normal_acts, axis=0)
        diff = mean_refusal - mean_normal
        
        plt.figure(figsize=(12, 6))
        plt.title('Mean Activation Differences')
        plt.xlabel('Neuron Index')
        plt.ylabel('Activation Difference')
        plt.plot(diff)
        plt.tight_layout()
        plt.savefig(f"{self.output_dir}/activation_differences.png")
        plt.close()
    
    def plot_pca(self, refusal_acts: np.ndarray, normal_acts: np.ndarray, n_components: int = 2):
        """Plot PCA of activations."""
        # Combine and normalize
        X = np.vstack([refusal_acts, normal_acts])
        X = (X - X.mean(0)) / (X.std(0) + 1e-8)
        
        # Fit PCA
        pca = PCA(n_components=min(n_components, X.shape[1]))
        X_pca = pca.fit_transform(X)
        
        # Plot
        plt.figure(figsize=(10, 8))
        plt.scatter(X_pca[:len(refusal_acts), 0], X_pca[:len(refusal_acts), 1], 
                   label='Refusal', alpha=0.6)
        plt.scatter(X_pca[len(refusal_acts):, 0], X_pca[len(refusal_acts):, 1], 
                   label='Normal', alpha=0.6)
        plt.legend()
        plt.title('PCA of Activations')
        plt.xlabel('PC1')
        plt.ylabel('PC2')
        plt.tight_layout()
        plt.savefig(f"{self.output_dir}/pca_plot.png")
        plt.close()
    
    def save_activations(self, activations: Dict[str, Any], filename: str):
        """Save activations to disk."""
        # Convert tensors to numpy for saving
        activations_np = {k: v.cpu().numpy().tolist() for k, v in activations.items()}
        with open(f"{self.output_dir}/{filename}.json", 'w') as f:
            json.dump(activations_np, f)