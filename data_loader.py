from typing import List, Dict, Any
import numpy as np
from tqdm import tqdm

class DataLoader:
    def __init__(self, config):
        self.config = config
        self.refusal_prompts = config.REFUSAL_PROMPTS
        self.normal_prompts = config.NORMAL_PROMPTS
    
    def get_prompts(self) -> Dict[str, List[str]]:
        """Return prompts organized by type."""
        return {
            "refusal": self.refusal_prompts,
            "normal": self.normal_prompts
        }
    
    def process_activations(self, activations_list: List[Dict]) -> np.ndarray:
        """Convert list of activation dicts to numpy array."""
        # Stack activations from all layers
        all_activations = []
        for act_dict in activations_list:
            # Flatten all layer activations into a single vector
            flat_act = np.concatenate([v.cpu().numpy().flatten() for v in act_dict.values()])
            all_activations.append(flat_act)
        return np.stack(all_activations)