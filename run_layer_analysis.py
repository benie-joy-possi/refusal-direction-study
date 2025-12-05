import json
from config import Config
from template_analysis import TemplateAnalyzer

def main():
    config = Config()
    
    if config.ANALYSIS_MODE == "templates":
        analyzer = TemplateAnalyzer(config)
        print("Starting template analysis...")
        
        # Get prompts from config
        refusal_prompts = config.REFUSAL_PROMPTS
        normal_prompts = config.NORMAL_PROMPTS
        
        # Run analysis
        results = analyzer.compare_templates(refusal_prompts, normal_prompts)
        
        # Save results
        results_path = f"{config.OUTPUT_DIR}/template_analysis_results.json"
        with open(results_path, 'w') as f:
            json.dump(results, f, indent=2)
            
        print(f"\nTemplate analysis complete! Results saved to {results_path}")
        print("\nTop templates by mean absolute difference:")
        for res in results[:5]:
            print(f"Template: {res['template'][:50]}...")
            print(f"  Mean difference: {res['mean_difference']:.4f}")
            print(f"  Top neuron: {res['top_neurons'][0]} (diff={res['top_neurons_diff'][0]:.4f})\n")
    
    else:
        print("Layer analysis is not supported with the current model configuration.")
        print("Set ANALYSIS_MODE = 'templates' in config.py")

if __name__ == "__main__":
    main()