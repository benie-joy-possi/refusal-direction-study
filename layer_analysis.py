import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import os

class LayerAnalyzer:
    def __init__(self, config):
        self.config = config
        self.output_dir = config.OUTPUT_DIR
        os.makedirs(self.output_dir, exist_ok=True)
    
    def load_layer_activations(self, layer_idx):
        """Load pre-saved activations for a specific layer"""
        try:
            refusal = np.load(f"{self.output_dir}/refusal_layer_{layer_idx}.npy")
            normal = np.load(f"{self.output_dir}/normal_layer_{layer_idx}.npy")
            return refusal, normal
        except FileNotFoundError:
            print(f"No saved activations found for layer {layer_idx}")
            return None, None
    
    def analyze_layer_differences(self, refusal_acts, normal_acts, layer_idx):
        """Analyze differences between refusal and normal activations for a layer"""
        if refusal_acts is None or normal_acts is None:
            return None
            
        # Calculate mean differences
        mean_diff = np.mean(refusal_acts, axis=0) - np.mean(normal_acts, axis=0)
        
        # Find most different neurons
        top_neurons = np.argsort(np.abs(mean_diff))[-10:][::-1]
        
        # Plotting
        plt.figure(figsize=(15, 5))
        
        # Plot 1: Distribution of differences
        plt.subplot(1, 2, 1)
        plt.hist(mean_diff, bins=50)
        plt.title(f'Layer {layer_idx}: Activation Differences')
        plt.xlabel('Difference (Refusal - Normal)')
        plt.ylabel('Count')
        
        # Plot 2: Top different neurons
        plt.subplot(1, 2, 2)
        plt.bar(range(10), mean_diff[top_neurons], 
                tick_label=[f'Neuron {i}' for i in top_neurons])
        plt.xticks(rotation=45, ha='right')
        plt.title(f'Layer {layer_idx}: Top Different Neurons')
        
        plt.tight_layout()
        plot_path = f"{self.output_dir}/layer_{layer_idx}_analysis.png"
        plt.savefig(plot_path, dpi=150)
        plt.close()
        
        return {
            'layer': layer_idx,
            'mean_diff': np.mean(np.abs(mean_diff)),
            'max_diff': np.max(np.abs(mean_diff)),
            'top_neurons': [(int(idx), float(mean_diff[idx])) for idx in top_neurons],
            'plot_path': plot_path
        }

    def run_analysis(self):
        """Run analysis across all specified layers"""
        results = []
        
        for layer_idx in tqdm(self.config.LAYERS_TO_ANALYZE, desc="Analyzing layers"):
            refusal_acts, normal_acts = self.load_layer_activations(layer_idx)
            if refusal_acts is not None:
                result = self.analyze_layer_differences(refusal_acts, normal_acts, layer_idx)
                if result:
                    results.append(result)
        
        # Sort results by mean difference
        results.sort(key=lambda x: x['mean_diff'], reverse=True)
        return results