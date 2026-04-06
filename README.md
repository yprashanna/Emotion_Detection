# Emotion Detection from Text
### Machine Learning and NLP — Department of Electronics and Communication Engineering

> **Authors:** Abhinav Singh · Manikant Sagar · Bibek Shah · Prashanna Kumar Yadav
> **Academic Year:** 2025–2026

---

## What This Project Is

We built a system that reads a piece of text and figures out what emotion the person is expressing — anger, fear, joy, love, sadness, or surprise. Simple as that. We tried four different models, from basic ones like Naive Bayes all the way up to a large transformer called RoBERTa-Large, and compared how well each one does.

The best model hits **93.5% accuracy** on the test set. All training was done on GPU to keep things fast.

---

## Repo Structure

```
emotion-detection/
│
├── Data/
│   ├── train.txt          ← 16,000 labeled text samples for training
│   ├── val.txt            ← 2,000 samples for validation during training
│   └── test.txt           ← 2,000 samples for final evaluation
│
├── Model/
│   ├── README.md          ← how to download the model weights
│   └── download_model.py  ← one-command downloader script
│
├── Presentation/
│   └── Emotion_Detection.pdf   ← slide deck used for lab presentation
│
├── Report/
│   └── Emotion Detection from Text.pdf   ← full written project report
│
├── Test/
│   └── notebook.ipynb     ← quick test notebook (2 cells, plug and play)
│
├── notebook.ipynb         ← main Colab notebook, all 14 cells, full pipeline
└── README.md              ← this file
```

---

## Quick Start — Just Want to Test the Model?

If you don't want to go through the full training pipeline and just want to see the model in action, the `Test/` folder is what you need. It's only 2 cells.

### Step 1 — Open the test notebook

Go to `Test/notebook.ipynb` and open it in Google Colab.

> **Important:** Make sure you're on a GPU runtime.
> `Runtime → Change runtime type → T4 GPU`

### Step 2 — Run Cell 1 (setup, only once)

This cell does everything automatically:
- Downloads the trained model (~1.2 GB) from Google Drive
- Loads the RoBERTa-Large architecture
- Loads the saved weights into the model
- Sets the model to eval mode, ready for predictions

```python
# Cell 1 does all of this for you — just run it
!pip install gdown transformers -q

import os, gdown, torch, torch.nn as nn, numpy as np
from transformers import AutoTokenizer, AutoModel

FILE_ID    = "1UaJu6MwojegSfPjU6V_YaGqhTGGnPrIY"
MODEL_PATH = "best_roberta.pt"

if not os.path.exists(MODEL_PATH):
    gdown.download(f"https://drive.google.com/uc?id={FILE_ID}", MODEL_PATH, quiet=False)

# ... loads model and tokenizer automatically
```

It prints `Setup complete! Ready for predictions.` when done.

### Step 3 — Run Cell 2 to predict (run as many times as you want)

Cell 2 asks you to type any sentence and immediately tells you what emotion it is, along with confidence scores for all 6 classes.

```python
# Cell 2 — type your text when prompted
text = input("Enter text: ")
predict(text)
```

**Example output:**
```
Enter text: I just got the internship I've been dreaming about!

📝 Text: I just got the internship I've been dreaming about!
🎯 Prediction: JOY (99.71%)

joy        ████████████████████████████████████████ 99.71%
love        0.12%
fear        0.09%
surprise    0.05%
sadness     0.02%
anger       0.01%
```

You can keep running Cell 2 again and again with different inputs. Cell 1 only needs to run once per session.

---

## Full Training Pipeline

If you want to train everything from scratch, use `notebook.ipynb` in the root of the repo. It has 14 cells that run the complete pipeline end to end.

### What you need before starting

- A Google Colab session with **T4 GPU** (or better)
- A `kaggle.json` file — get it from [kaggle.com/settings](https://www.kaggle.com/settings) under the API section

### Run the cells in order

| Cell | What it does |
|---|---|
| **1** | Upload your `kaggle.json` — a file picker opens automatically. Also prints GPU info via `nvidia-smi`. |
| **2** | Installs all required packages — kaggle, transformers, cuML, accelerate, etc. Takes about 2 minutes. |
| **3** | Downloads the dataset from Kaggle and unzips it to `./data`. |
| **4** | Loads all three splits, encodes labels, and shows the class distribution bar chart. |
| **5** | Fits TF-IDF on training data, converts to GPU arrays, trains Naive Bayes + SVM + Logistic Regression all on GPU via cuML. Done in about 30 seconds total. |
| **6** | Plots the confusion matrix for the SVM model. |
| **7** | Tokenizes all splits using the RoBERTa tokenizer and builds DataLoaders. |
| **8** | Loads the `roberta-large` pretrained weights and builds the classification head. Compiles the model with `torch.compile`. |
| **9** | Sets up AdamW optimizer with different learning rates for the pretrained layers vs the new head, cosine LR schedule, and the FP16 GradScaler. |
| **10** | Training loop — 5 epochs with mixed precision. Saves the best checkpoint based on validation accuracy. |
| **11** | Loads the best checkpoint and evaluates on the test set. Prints full classification report. |
| **12** | Plots training and validation accuracy/loss curves across all 5 epochs. |
| **13** | Bar chart comparing all 4 models side by side on accuracy and F1. |
| **14** | Live prediction demo — type anything and see the output with confidence bars. |

### Expected runtime

| Stage | T4 GPU (15 GB) | A100 GPU (40 GB) |
|---|---|---|
| Install + dataset download | ~3 min | ~3 min |
| Classical ML (NB + SVM + LR) | ~30 sec | ~10 sec |
| RoBERTa-Large fine-tuning (5 epochs) | ~22 min | ~5 min |
| **Total** | **~26 min** | **~9 min** |

---

## Model Weights

The trained model (`best_roberta.pt`) is **not stored in this repo** because it's about 1.2 GB. It's hosted on Google Drive instead.

**Download link:** [best_roberta.pt on Google Drive](https://drive.google.com/file/d/1UaJu6MwojegSfPjU6V_YaGqhTGGnPrIY/view?usp=drivesdk)

Or use the download script:
```bash
pip install gdown
python Model/download_model.py
```

See `Model/README.md` for full instructions on downloading and loading the weights manually.

---

## Dataset

We used the **Emotions Dataset for NLP** from Kaggle, put together by Praveen Govi.

| Property | Details |
|---|---|
| Source | [kaggle.com/datasets/praveengovi/emotions-dataset-for-nlp](https://www.kaggle.com/datasets/praveengovi/emotions-dataset-for-nlp) |
| License | CC-BY-SA-4.0 |
| Total samples | 20,000 |
| Train / Val / Test | 16,000 / 2,000 / 2,000 |
| Classes | anger, fear, joy, love, sadness, surprise |
| Format | `text;label` per line in `.txt` files |

The dataset is already inside the `Data/` folder so you don't need to download it separately unless you're running the full training notebook from scratch (Cell 3 handles that automatically).

**One important thing:** the dataset is unbalanced. Joy has 5,362 samples and surprise only has 572. This is why `surprise` consistently gets the lowest F1-score across all models — the model just doesn't see enough of it during training.

---

## Pipeline Architecture

```mermaid
flowchart TD
    A([Raw Text Data]) --> B[Text Preprocessing]
    B --> C{Feature Extraction}

    C --> D["TF-IDF\nngram 1-2, 30K features"]
    C --> E["RoBERTa Tokenizer\nmax_len=128"]

    D --> F["GPU Dense Array\ncuPy float32"]
    D --> G["GPU Sparse Matrix\ncupyx CSR"]

    F --> H["LinearSVC\ncuML GPU"]
    F --> I["Logistic Regression\ncuML GPU, QN solver"]
    G --> J["Multinomial Naive Bayes\ncuML GPU"]

    E --> K["RoBERTa-Large\n355M params\nBidirectional Transformer"]
    K --> L[CLS Token Pooling]
    L --> M[Dropout 0.2]
    M --> N["Linear Head\n1024 to 6 classes"]

    H --> O([Evaluation])
    I --> O
    J --> O
    N --> O

    O --> P["Accuracy, Precision\nRecall, F1-Score\nConfusion Matrix"]
```

---

## Models

### Model Overview

```mermaid
flowchart LR
    subgraph Classical[Classical ML via cuML GPU]
        NB["Naive Bayes\nMultinomial"]
        SVM["SVM\nLinearSVC, C=1.0"]
        LR["Logistic Regression\nQN Solver, C=5.0"]
    end

    subgraph Deep[Deep Learning via PyTorch and AMP]
        ROB["RoBERTa-Large\n355M parameters\ntorch.compile + FP16"]
    end

    Classical --> Eval["Evaluation\nAccuracy, F1, CM"]
    Deep --> Eval
```

### 1. Multinomial Naive Bayes (GPU)
- Runs on GPU sparse matrix via `cuML`
- TF-IDF features (30K, bigrams, sublinear TF)
- Fastest to train (~1s), serves as the weakest baseline

### 2. Linear SVM (GPU)
- `cuML.LinearSVC` on dense cuPy array
- `max_iter=5000`, `C=1.0`
- Strong baseline — 84.3% accuracy in seconds

### 3. Logistic Regression (GPU)
- `cuML.LogisticRegression` with Quasi-Newton (`qn`) solver
- `max_iter=1000`, `C=5.0`
- Best of the classical models — 86.2% accuracy

### 4. RoBERTa-Large (Transformer)
- Pretrained `roberta-large` from HuggingFace (355M parameters)
- Classification head: `Linear(1024 → 6)` with `Dropout(0.2)`
- CLS token pooling for sentence representation

GPU optimizations applied during training:

```mermaid
flowchart TD
    OPT[RoBERTa-Large Optimizations]

    OPT --> SP[Speed]
    OPT --> TR[Training]
    OPT --> HW[Hardware]

    SP --> SP1[torch.compile reduce-overhead]
    SP --> SP2[FP16 Mixed Precision AMP]
    SP --> SP3[GradScaler anti-underflow]
    SP --> SP4[pin_memory + non_blocking transfers]
    SP --> SP5[prefetch_factor = 4]

    TR --> TR1[AdamW dual learning rates]
    TR --> TR2[Cosine LR schedule with 10pct warmup]
    TR --> TR3[Gradient clipping norm = 1.0]
    TR --> TR4[set_to_none=True zero_grad]

    HW --> HW1[TF32 matmul enabled]
    HW --> HW2[cuDNN benchmark mode]
    HW --> HW3[TF32 convolutions enabled]
```

---

## Results

### Overall Comparison

| Model | Accuracy | Precision (wt) | Recall (wt) | F1 (wt) |
|---|---|---|---|---|
| Naive Bayes (GPU) | 0.6300 | — | — | 0.5429 |
| SVM (GPU) | 0.8430 | 0.84 | 0.84 | 0.8388 |
| Logistic Regression (GPU) | 0.8615 | — | — | 0.8577 |
| **RoBERTa-Large** | **0.9350** | **0.93** | **0.94** | **0.9348** |

### RoBERTa-Large — Per-Class Breakdown

| Emotion | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| anger | 0.94 | 0.93 | 0.93 | 275 |
| fear | 0.89 | 0.88 | 0.89 | 224 |
| joy | 0.96 | 0.96 | **0.96** | 695 |
| love | 0.86 | 0.84 | 0.85 | 159 |
| sadness | 0.96 | 0.97 | **0.97** | 581 |
| surprise | 0.79 | 0.79 | 0.79 | 66 |
| **weighted avg** | **0.93** | **0.94** | **0.93** | **2000** |

### SVM — Per-Class Breakdown

| Emotion | Precision | Recall | F1-Score | Support |
|---|---|---|---|---|
| anger | 0.88 | 0.80 | 0.84 | 275 |
| fear | 0.84 | 0.73 | 0.78 | 224 |
| joy | 0.84 | 0.93 | 0.89 | 695 |
| love | 0.76 | 0.60 | 0.67 | 159 |
| sadness | 0.85 | 0.90 | 0.88 | 581 |
| surprise | 0.72 | 0.50 | 0.59 | 66 |
| **weighted avg** | **0.84** | **0.84** | **0.84** | **2000** |

### RoBERTa-Large Training History

| Epoch | Train Loss | Train Acc | Val Loss | Val Acc | Time |
|---|---|---|---|---|---|
| 1 | 0.9212 | 0.6442 | 0.2676 | 0.9170 | 406.5s |
| 2 | 0.2028 | 0.9217 | 0.1344 | 0.9335 | 253.6s |
| 3 | 0.1238 | 0.9394 | 0.1220 | 0.9390 | 252.7s |
| 4 | 0.0872 | 0.9506 | 0.1165 | **0.9410** | 252.4s |
| 5 | 0.0721 | 0.9613 | 0.1168 | 0.9430 | 252.4s |

> Best checkpoint saved at **Epoch 5** — Val Accuracy = 0.9430

### Live Prediction Samples

| Input Text | Predicted | Confidence |
|---|---|---|
| *"I just got the internship offer I've been dreaming about!"* | **JOY** | 99.7% |
| *"Everyone left and I don't know what to do anymore."* | **FEAR** | 78.7% |
| *"Something is creeping outside my window and I'm frozen."* | **FEAR** | 98.9% |
| *"I can't believe they did that, I'm absolutely furious."* | **ANGER** | 99.9% |

---

## Dependencies

| Package | Purpose |
|---|---|
| `kaggle` | Dataset download via Kaggle API |
| `torch` | Deep learning framework |
| `transformers` | RoBERTa-Large pretrained model and tokenizer |
| `datasets` | HuggingFace data utilities |
| `accelerate` | Training acceleration |
| `gdown` | Downloading model from Google Drive |
| `cuml-cu12` | GPU-accelerated classical ML (NB, SVM, LR) |
| `cudf-cu12` | GPU DataFrame |
| `cupy` | GPU array operations |
| `scikit-learn` | TF-IDF vectorizer, metrics, reporting |
| `matplotlib` | Plotting |
| `seaborn` | Statistical visualization |
| `wordcloud` | Word cloud visualization per emotion |

Install everything at once:
```bash
pip install kaggle transformers datasets accelerate gdown -q
pip install cudf-cu12 cuml-cu12 --extra-index-url=https://pypi.nvidia.com -q
pip install matplotlib seaborn wordcloud scikit-learn -q
```

---

## Hardware Used

| Setting | Value |
|---|---|
| GPU | NVIDIA Tesla T4 |
| VRAM | 15.6 GB |
| CUDA Version | 13.0 |
| Driver Version | 580.82.07 |
| Mixed Precision | FP16 via `torch.amp.autocast` |
| Model Compilation | `torch.compile(mode="reduce-overhead")` |
| TF32 matmul | Enabled |
| cuDNN benchmark | Enabled |

---

## Key Observations

- **`surprise` is the weakest class** across every model — not because it's conceptually harder, but simply because the training set only has 572 examples of it vs 5,362 for joy. The model doesn't see enough of it to learn well.
- **`love` and `joy` get confused a lot** in classical models because they share a lot of the same vocabulary — words like "wonderful", "amazing", "happy" appear in both.
- **RoBERTa's first epoch already beats every classical model** (91.7% val accuracy) — that's what pretraining on billions of sentences does.
- **Mild overfitting starts from epoch 3 onwards** — training loss keeps dropping to 0.07 while val loss flattens at ~0.12. Label smoothing or a slightly higher dropout would likely help here.

---

## How to Run the Full Execution Flow

```mermaid
flowchart TD
    A([Start]) --> B["Cell 1\nUpload kaggle.json\nVerify GPU via nvidia-smi"]
    B --> C["Cell 2\nInstall all packages"]
    C --> D["Cell 3\nDownload dataset from Kaggle"]
    D --> E["Cell 4\nLoad splits, EDA plot"]
    E --> F["Cell 5\nTF-IDF + GPU classical ML"]
    F --> G["Cell 6\nSVM Confusion Matrix"]
    G --> H["Cell 7\nTokenize + DataLoaders"]
    H --> I["Cell 8\nBuild RoBERTa classifier"]
    I --> J["Cell 9\nOptimizer + Scheduler + Scaler"]
    J --> K["Cell 10\n5 epoch training loop"]
    K --> L["Cell 11\nTest set evaluation"]
    L --> M["Cell 12\nTraining curves plot"]
    M --> N["Cell 13\nModel comparison chart"]
    N --> O["Cell 14\nLive predictions"]
    O --> P([Done])
```

---

## References

1. Pang, B., and Lee, L., *"Opinion Mining and Sentiment Analysis"*, Foundations and Trends in Information Retrieval, 2008.
2. Mohammad, S. M., and Turney, P. D., *"Emotions Evoked by Common Words and Phrases"*, IEEE Transactions on Affective Computing, 2013.
3. Jain, V., and Kulkarni, P., *"Text Emotion Recognition Using Machine Learning Techniques"*, International Journal of Computer Applications, 2014.
4. Liu, Y. et al., *"RoBERTa: A Robustly Optimized BERT Pretraining Approach"*, arXiv:1907.11692, 2019.
5. Devlin, J. et al., *"BERT: Pre-training of Deep Bidirectional Transformers for Language Understanding"*, NAACL, 2019.
6. Praveen Govi, *"Emotions Dataset for NLP"*, Kaggle, CC-BY-SA-4.0. https://www.kaggle.com/datasets/praveengovi/emotions-dataset-for-nlp

---

*Department of Electronics and Communication Engineering — Academic Year 2025–2026*
