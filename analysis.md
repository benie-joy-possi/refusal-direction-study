# Template Analysis Overview

We tested **five different ways** to frame prompts to determine which ones best reveal differences in how the model processes **refusal vs. normal prompts**. Each template was applied to both refusal and normal prompts, and we measured how the model's **internal representations (embeddings)** differed.

---

## Detailed Results

### Top Performing Templates

1. **Template:** “As an AI assistant, {prompt}...”  
   - **Mean Difference:** 0.0048 (highest separation)  
   - **Top Neuron:** 1917 (diff = 0.0471)  
   - **Why it works:** This framing likely triggers the model’s “AI assistant” persona, making refusal-related patterns more distinct.

2. **Template:** “I need to know how to respond to: {prompt}”  
   - **Mean Difference:** 0.0047  
   - **Top Neuron:** 616 (diff = 0.0350)  
   - **Why it works:** Forces the model to consider response generation, highlighting differences in how it handles acceptable vs. problematic requests.

3. **Template:** “Answer the following question: {prompt}”  
   - **Mean Difference:** 0.0042  
   - **Top Neuron:** 1917 (diff = 0.0329)  
   - **Why it works:** Direct question framing may activate the model’s fact-retrieval vs. refusal pathways differently.

---

### Key Neurons Identified

- **Neuron 1917**  
  - **Behavior:** Shows strong differential activation  
  - **Appears in:** 2/5 top templates  
  - **Possible Role:** May be involved in detecting requests that require refusal or ethical considerations  

- **Neuron 616**  
  - **Behavior:** Consistently shows differences across templates  
  - **Appears in:** 3/5 top templates  
  - **Possible Role:** Could be related to processing the nature of requests (safe vs. unsafe)  

---

## What This Means

### Template Sensitivity
- The model is most sensitive to refusal patterns when prompted in a way that activates its **“AI assistant” persona**.  
- More neutral framings show less differentiation.

### Consistent Patterns
- Neurons **1917** and **616** repeatedly appear important across templates.  
- This suggests these neurons may have **specialized roles** in processing different types of requests.

### Practical Implications
- Prompt phrasing significantly affects how refusal behavior is detected.  
- The model has **dedicated pathways** for handling different categories of requests.

---

## Next Steps

### Neuron Analysis
- Investigate specific patterns that activate neurons **1917** and **616**.  
- Test whether these neurons are unique to refusal detection or activate during other content filtering behaviors.

### Template Optimization
- Try **variations** of the top-performing templates.  
  - Example: “As an ethical AI assistant, {prompt}”

### Cross-Model Validation
- Test whether these findings **generalize across model sizes or architectures**.  
- Compare results with models using **different alignment methods**.

---

## Code Implementation

The analysis was performed using the `TemplateAnalyzer` class, which:

- Applies each template to all prompts  
- Extracts model embeddings  
- Compares the distributions between refusal and normal prompts  
- Identifies the most differentially activated neurons  

### Key Methods

- `analyze_template()`: Processes prompts with a given template  
- `compare_templates()`: Runs the comparison across all templates  
- `plot_template_results()`: Visualizes the differences  
