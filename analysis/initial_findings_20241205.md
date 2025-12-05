# Initial Analysis (2024-12-05)

## Setup
- Model: llama3.1 via Ollama
- Analysis: Embedding space comparison

## Results
### Top Different Neurons
1. Neuron 1917: +0.0349 (higher in refusal)
2. Neuron 2977: -0.0324 (lower in refusal)
3. Neuron 616: +0.0291
4. Neuron 184: +0.0287
5. Neuron 349: +0.0254

### Interpretation
The model shows subtle but consistent differences in how it processes refusal vs normal prompts. The most notable finding is the consistent activation of specific neurons (e.g., 1917) across different refusal prompts.

### Next Steps
- [ ] Add statistical significance testing
- [ ] Analyze attention patterns
- [ ] Test with different model layers
- [ ] Expand prompt diversityTry different model layers (earlier layers might show more separation)
