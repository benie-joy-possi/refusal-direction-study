# Refusal Direction Study

This project analyzes how language models process and respond to different types of prompts, with a focus on understanding refusal behavior.

## Key Findings (Initial Analysis)

### Data
- **Refusal Prompts**: 25 examples
- **Normal Prompts**: 24 examples
- **Embedding Dimension**: 4096

### Key Observations
1. **Activation Patterns**:
   - Both prompt types show near-zero mean activations
   - Most significant neuron difference: 0.0349 (Neuron 1917)
   - Top neurons showing consistent differences: 1917, 2977, 616, 184, 349

2. **Visual Analysis**:
   - Minimal separation between refusal and normal prompts in embedding space
   - Small but consistent differences in specific neurons

### Next Steps
- Further analysis of attention patterns
- Experiment with different model layers
- Expand prompt diversity
- Statistical significance testing

## Setup
```bash
pip install -r requirements.txt
```

## Usage
```bash
python main.py
python analyze_activations.py
```
