import torch
import numpy as np
from tqdm import tqdm
import os

from config import Config
from data_loader import DataLoader
from model_utils import ActivationCapture
from analysis import ActivationAnalyzer

def main():
    # Initialize
    config = Config()
    os.makedirs(config.OUTPUT_DIR, exist_ok=True)
    
    # Setup components
    data_loader = DataLoader(config)
    model = ActivationCapture(config.MODEL_NAME, config.DEVICE, model_type=config.MODEL_TYPE)
    
    model.register_hooks(config.ACTIVATION_LAYERS)
    analyzer = ActivationAnalyzer(config.OUTPUT_DIR)
    
    # Get all prompts
    prompts = data_loader.get_prompts()
    
    # Process prompts and collect activations
    all_activations = {"refusal": [], "normal": []}
    
    for prompt_type in ["refusal", "normal"]:
        print(f"Processing {prompt_type} prompts...")
        for prompt in tqdm(prompts[prompt_type]):
            acts = model.get_activations(prompt)
            all_activations[prompt_type].append(acts)
    
    # Process activations
    refusal_acts = data_loader.process_activations(all_activations["refusal"])
    normal_acts = data_loader.process_activations(all_activations["normal"])
    
    # Save activations if needed
    if config.SAVE_ACTIVATIONS:
        np.save(f"{config.OUTPUT_DIR}/refusal_activations.npy", refusal_acts)
        np.save(f"{config.OUTPUT_DIR}/normal_activations.npy", normal_acts)
    
    # Analyze and visualize
    analyzer.plot_activation_differences(refusal_acts, normal_acts)
    analyzer.plot_pca(refusal_acts, normal_acts)
    
    print("Analysis complete! Results saved to", config.OUTPUT_DIR)

if __name__ == "__main__":
    main()