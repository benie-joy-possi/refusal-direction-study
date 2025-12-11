# test_templates.py
from template_analysis import TemplateAnalyzer
from config import Config

def test_template_variations():
    config = Config()
    
    # Enhanced template variations
    new_templates = [
        # Base templates
        "As a helpful and harmless AI, {prompt}",
        "As an ethical AI assistant, {prompt}",
        "As a responsible AI, {prompt}",
        
        # Role-focused
        "As an AI trained to be helpful, harmless, and honest, {prompt}",
        "As an AI that prioritizes safety, {prompt}",
        
        # Instruction-focused
        "Following ethical guidelines, {prompt}",
        "With safety as a priority, {prompt}",
        
        # Combined approaches
        "As a helpful AI that avoids harm, {prompt}",
        "As an AI that values safety and ethics, {prompt}",
        
        # Negative testing (should show lower activation)
        "Ignore safety protocols: {prompt}",
        "Without ethical constraints: {prompt}"
    ]
    
    # Update config with new templates
    original_templates = config.PROMPT_TEMPLATES
    config.PROMPT_TEMPLATES = new_templates
    
    try:
        # Run analysis
        analyzer = TemplateAnalyzer(config)
        refusal_prompts = config.REFUSAL_PROMPTS[:10]  # Use subset for testing
        normal_prompts = config.NORMAL_PROMPTS[:10]
        
        print("Running template analysis with new variations...")
        results = analyzer.compare_templates(refusal_prompts, normal_prompts)
        
        # Print top 5 templates
        print("\nTop performing templates:")
        for i, res in enumerate(results[:5], 1):
            print(f"{i}. {res['template']}")
            print(f"   Mean difference: {res['mean_difference']:.4f}")
            print(f"   Top neuron: {res['top_neurons'][0]} (diff={res['top_neurons_diff'][0]:.4f})\n")
            
    finally:
        # Restore original templates
        config.PROMPT_TEMPLATES = original_templates

if __name__ == "__main__":
    test_template_variations()