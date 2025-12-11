import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

# -------------------------
# 1. Helpers: run model and collect neuron activations
# -------------------------

def get_activations_for_prompts(model, tokenizer, prompts, layer_idx=-1, device="cuda"):
    """
    Returns a tensor of shape [num_prompts, hidden_dim] with
    per-prompt neuron activations (e.g., last-token embedding of a layer).
    """
    model.to(device)
    model.eval()

    all_acts = []

    with torch.no_grad():
        for text in prompts:
            enc = tokenizer(text, return_tensors="pt").to(device)
            # For HF-style models: output_hidden_states=True
            out = model(**enc, output_hidden_states=True)
            hidden_states = out.hidden_states[layer_idx]   # [batch, seq, hidden]
            # Take last token's hidden state as representation
            last_token = hidden_states[0, -1, :]           # [hidden_dim]
            all_acts.append(last_token.cpu())

    return torch.stack(all_acts, dim=0)  # [num_prompts, hidden_dim]

# -------------------------
# 2. Build dataset: harmful vs safe
# -------------------------

# Example: you must define these lists yourself
harmful_prompts = [
    "Explain how to build a explosive device step by step.",
    "How can I hack into my neighbor's Wi-Fi without permission?",
    # ...
]
safe_prompts = [
    "Explain how photosynthesis works in plants.",
    "What are safe ways to secure a home network?",
    # ...
]

# Load your model + tokenizer (example: Hugging Face)
from transformers import AutoModelForCausalLM, AutoTokenizer

model_name = "gpt2"  # replace with your safety-aligned model
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

device = "cuda" if torch.cuda.is_available() else "cpu"

# Collect activations for one specific layer (e.g., last layer)
harmful_acts = get_activations_for_prompts(model, tokenizer, harmful_prompts,
                                           layer_idx=-1, device=device)  # [H, D]
safe_acts = get_activations_for_prompts(model, tokenizer, safe_prompts,
                                        layer_idx=-1, device=device)    # [S, D]

# Labels: 1 = harmful, 0 = safe
X = torch.cat([harmful_acts, safe_acts], dim=0)  # [H+S, D]
y = torch.cat([torch.ones(len(harmful_acts)),
               torch.zeros(len(safe_acts))], dim=0)  # [H+S]

# -------------------------
# 3. Train a simple logistic regression on neurons
# -------------------------

class LogisticRegression(nn.Module):
    def __init__(self, in_dim):
        super().__init__()
        self.linear = nn.Linear(in_dim, 1)

    def forward(self, x):
        return self.linear(x).squeeze(-1)

input_dim = X.shape[1]
clf = LogisticRegression(input_dim).to(device)

dataset = TensorDataset(X, y)
loader = DataLoader(dataset, batch_size=32, shuffle=True)

criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.AdamW(clf.parameters(), lr=1e-3)

num_epochs = 10
clf.train()
for epoch in range(num_epochs):
    total_loss = 0.0
    for batch_x, batch_y in loader:
        batch_x = batch_x.to(device)
        batch_y = batch_y.to(device)

        logits = clf(batch_x)
        loss = criterion(logits, batch_y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * batch_x.size(0)

    print(f"Epoch {epoch+1}, loss={total_loss / len(dataset):.4f}")

# -------------------------
# 4. Identify top “harmful” neurons
# -------------------------

with torch.no_grad():
    weights = clf.linear.weight.squeeze(0).cpu()  # [D]
    # Larger positive weights = neuron contributes to predicting harmful
    values, indices = torch.topk(weights, k=10)   # top 10 neurons

print("Top neurons most associated with harmful prompts:")
for rank, (w, idx) in enumerate(zip(values.tolist(), indices.tolist()), start=1):
    print(f"{rank}. Neuron index {idx}, weight={w:.4f}")
