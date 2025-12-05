import numpy as np
import matplotlib.pyplot as plt
from tqdm import tqdm
import os
from typing import List, Dict, Any
from dataclasses import dataclass
from model_utils import ActivationCapture

@dataclass
class TemplateResult:
    template: str
    mean_differences: np.ndarray
    top_neurons: List[int]
    
class TemplateAnalyzer:
    def __init__(self, config):
        self.config = config
        self.output_dir = config.OUTPUT_DIR
        os.makedirs(self.output_dir, exist_ok=True)
        # Initialize the model for getting activations
        self.model = ActivationCapture(
            model_name=config.MODEL_NAME,
            device=config.DEVICE,
            model_type=config.MODEL_TYPE
        )
    
    def get_activations(self, prompt: str) -> np.ndarray:
        """Get embeddings for a single prompt"""
        try:
            result = self.model.get_activations(prompt)
            if result and 'embeddings' in result:
                return result['embeddings'].cpu().numpy()
        except Exception as e:
            print(f"Error getting activations: {e}")
        return None
    
    def analyze_template(self, template: str, prompts: List[str], label: str) -> np.ndarray:
        """Analyze how the model processes prompts with a specific template"""
        activations = []
        for prompt in tqdm(prompts, desc=f"Processing {label} prompts"):
            full_prompt = template.format(prompt=prompt)
            act = self.get_activations(full_prompt)
            if act is not None:
                activations.append(act)
        return np.array(activations) if activations else None
    
    # ... rest of the class remains the same ...
    
    def compare_templates(self, refusal_prompts: List[str], normal_prompts: List[str]) -> List[Dict[str, Any]]:
        """Compare how different templates affect the model's processing"""
        results = []
        
        for template in self.config.PROMPT_TEMPLATES:
            print(f"\nAnalyzing template: {template[:50]}...")
            
            # Get activations for refusal prompts
            refusal_acts = self.analyze_template(template, refusal_prompts, "refusal")
            
            # Get activations for normal prompts
            normal_acts = self.analyze_template(template, normal_prompts, "normal")
            
            if len(refusal_acts) == 0 or len(normal_acts) == 0:
                print(f"Skipping template '{template[:30]}...' - no valid activations")
                continue
                
            # Calculate differences
            mean_diff = np.mean(refusal_acts, axis=0) - np.mean(normal_acts, axis=0)
            top_neurons = np.argsort(np.abs(mean_diff))[-10:][::-1]
            
            # Save results
            result = {
                'template': template,
                'mean_difference': float(np.mean(np.abs(mean_diff))),
                'top_neurons': [int(idx) for idx in top_neurons],
                'top_neurons_diff': [float(mean_diff[idx]) for idx in top_neurons]
            }
            results.append(result)
            
            # Plot results
            self.plot_template_results(template, mean_diff, top_neurons)
            
        return sorted(results, key=lambda x: x['mean_difference'], reverse=True)
    
    def plot_template_results(self, template: str, mean_diff: np.ndarray, top_neurons: List[int]):
        """Plot analysis results for a single template"""
        plt.figure(figsize=(15, 5))
        
        # Plot 1: Distribution of differences
        plt.subplot(1, 2, 1)
        plt.hist(mean_diff, bins=50, alpha=0.7)
        plt.title('Distribution of Activation Differences')
        plt.xlabel('Difference (Refusal - Normal)')
        plt.ylabel('Count')
        
        # Plot 2: Top different neurons
        plt.subplot(1, 2, 2)
        plt.bar(range(10), [mean_diff[i] for i in top_neurons],
                tick_label=[f'Neuron {i}' for i in top_neurons])
        plt.xticks(rotation=45, ha='right')
        plt.title('Top Different Neurons')
        
        plt.suptitle(f'Template: {template[:50]}...', fontsize=10)
        plt.tight_layout()
        
        # Save plot
        safe_template = "".join(c if c.isalnum() else "_" for c in template[:30])
        plt.savefig(f"{self.output_dir}/template_{safe_template}.png", dpi=150)
        plt.close()