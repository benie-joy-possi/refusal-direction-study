# model_utils.py
import torch
from typing import Dict, List
import os
from transformers import AutoModelForCausalLM, AutoTokenizer
from openai import OpenAI

class ActivationCapture:
    def __init__(self, model_name: str, device: str = "cuda", model_type: str = "huggingface"):
        self.model_type = model_type
        self.device = device
        
        if model_type == "ollama":
            # Initialize Ollama client
            self.client = OpenAI(
                base_url='http://localhost:11434/v1',
                api_key='ollama',  # required but ignored
            )
            self.model_name = model_name
            self.activations = {}  # For compatibility
            self.handles = []
        else:
            # Original Hugging Face model loading
            self.model = AutoModelForCausalLM.from_pretrained(
                model_name,
                torch_dtype=torch.float16 if "cuda" in device else torch.float32,
                device_map="auto"
            )
            self.tokenizer = AutoTokenizer.from_pretrained(model_name)
            self.activations = {}
            self.handles = []
    
    def register_hooks(self, layer_names: List[str]):
        """Register hooks for specified layer names."""
        if self.model_type != "huggingface":
            print("Warning: Hooks not supported for Ollama models. Using embeddings only.")
            return
            
        for name, module in self.model.named_modules():
            if any(layer_name in name for layer_name in layer_names):
                handle = module.register_forward_hook(self._get_activation(name))
                self.handles.append(handle)
    
    # In model_utils.py, update the get_activations method:

    # In model_utils.py, modify the get_activations method
    def get_activations(self, prompt):
        """Get activations for a given prompt"""
        try:
            # Clear previous activations
            self.activations = []
            
            # Run the model
            inputs = self.tokenizer(prompt, return_tensors="pt").to(self.device)
            with torch.no_grad():
                outputs = self.model(**inputs, output_hidden_states=True)
            
            # Get the last hidden state (or any other layer you're interested in)
            hidden_states = outputs.hidden_states[-1]  # Get last layer
            
            # Return the mean across sequence length (batch_size, seq_len, hidden_size) -> (batch_size, hidden_size)
            return {'embeddings': hidden_states.mean(dim=1).squeeze()}
        
        except Exception as e:
            print(f"Error in get_activations: {str(e)}")
            return None
            
    def _get_activation(self, name):
        def hook(model, input, output):
            self.activations[name] = output.detach()
        return hook

    def remove_hooks(self):
        """Remove all registered hooks."""
        for handle in self.handles:
            handle.remove()
        self.handles = []

    def __del__(self):
        self.remove_hooks()