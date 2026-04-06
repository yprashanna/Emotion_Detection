# Model Weights

The trained model file (`best_roberta.pt`) is not included in this repository because it's about **1.2 GB** which is way over GitHub's file size limit.

---

## Download the model

The weights are hosted on Google Drive. You can download it in two ways:

### Option 1 — Run the download script (recommended)

```bash
pip install gdown
python download_model.py
```

This will automatically download `best_roberta.pt` into this folder and you're good to go.

### Option 2 — Manual download

Click the link below, download the file, and place it inside this `model/` folder:

🔗 [Download best_roberta.pt from Google Drive](https://drive.google.com/file/d/1UaJu6MwojegSfPjU6V_YaGqhTGGnPrIY/view?usp=drivesdk)

---

## Model details

| Property | Value |
|---|---|
| Base model | `roberta-large` (HuggingFace) |
| Parameters | 355 million |
| Fine-tuned on | Emotions Dataset for NLP (16,000 samples) |
| Task | 6-class emotion classification |
| Classes | anger, fear, joy, love, sadness, surprise |
| Test accuracy | 93.5% |
| Weighted F1 | 0.9348 |
| Training epochs | 5 |
| File size | ~1.2 GB |
| Format | PyTorch state dict (`.pt`) |

---

## How to load the model in code

```python
import torch
from transformers import AutoModel, AutoTokenizer
import torch.nn as nn

class EmotionClassifier(nn.Module):
    def __init__(self, num_classes=6):
        super().__init__()
        self.roberta = AutoModel.from_pretrained("roberta-large")
        self.drop    = nn.Dropout(0.2)
        self.fc      = nn.Linear(1024, num_classes)

    def forward(self, input_ids, attention_mask):
        out    = self.roberta(input_ids=input_ids, attention_mask=attention_mask)
        pooled = out.last_hidden_state[:, 0, :]
        return self.fc(self.drop(pooled))

device    = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model     = EmotionClassifier().to(device)
model.load_state_dict(torch.load("model/best_roberta.pt", map_location=device))
model.eval()
print("Model loaded successfully.")
```

---

## After loading — run a prediction

```python
from transformers import AutoTokenizer
import numpy as np

tokenizer = AutoTokenizer.from_pretrained("roberta-large")
classes   = ["anger", "fear", "joy", "love", "sadness", "surprise"]

def predict(text):
    enc  = tokenizer(text, return_tensors="pt", truncation=True,
                     max_length=128, padding="max_length")
    ids  = enc["input_ids"].to(device)
    mask = enc["attention_mask"].to(device)

    with torch.no_grad():
        logits = model(ids, mask)
    probs  = torch.softmax(logits, dim=-1)[0].cpu().numpy()
    pred   = classes[np.argmax(probs)]
    conf   = np.max(probs)

    print(f"Emotion : {pred.upper()}  ({conf:.1%} confidence)")
    for emo, p in sorted(zip(classes, probs), key=lambda x: -x[1]):
        print(f"  {emo:<10} {'█' * int(p*40)} {p:.1%}")

predict("I just got the internship I've been dreaming about!")
```

---

> If you run into any issues downloading or loading the model, open an issue or reach out to any of the team members listed in the main README.
