# LLM Safety Neuron Analysis

This project analyzes and identifies neurons in language models that are responsible for detecting and responding to harmful or unsafe content. By understanding these neurons, we can better understand how language models process and respond to different types of content.

## Features

- Neuron activation analysis for different prompt categories
- Identification of safety-related neurons
- Visualization of neuron activations
- Template-based analysis of model behavior
- Layer-wise analysis of model activations
- Comparison between harmful and normal prompts
- Support for local Ollama models

## Project Structure

```
.
├── config.py              # Configuration settings and prompt templates
├── harm_detector_neuron.py # Core neuron analysis functionality
├── template_analysis.py   # Template-based analysis tools
├── layer_analysis.py      # Layer-wise analysis utilities
├── model_utils.py         # Model loading and utility functions
├── neuron_ablation.py     # Neuron ablation experiments
├── requirements.txt       # Project dependencies
└── results/               # Directory for analysis outputs
```

## Installation

1. Clone the repository:
   ```bash
   git clone https://github.com/benie-joy-possi/llm-safety-neurons.git
   cd llm-safety-neurons
   ```

2. Create and activate a virtual environment:
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   ```

3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

### Harm Neuron Detection
Analyze how the model processes potentially harmful content:
```bash
python harm_detector_neuron.py
```

### Template Analysis
Compare model behavior across different prompt templates:
```bash
python template_analysis.py
```

### Layer Analysis
Run layer-wise analysis of model activations:
```bash
python layer_analysis.py
```

## Configuration

Modify `config.py` to adjust:
- Model settings (name, device, type)
- Layer analysis parameters
- Prompt templates for different categories
- Analysis thresholds and parameters

## Results

Analysis results are saved in the `results/` directory, including:
- `harm_neuron_analysis.json`: Detailed neuron activation data
- `template_analysis_results.json`: Model behavior analysis results
- Layer activation visualizations
- Neuron importance rankings

## Contributing

Contributions are welcome! Please follow these steps:
1. Fork the repository
2. Create a new branch
3. Make your changes
4. Commit and push your changes
5. Create a pull request

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
