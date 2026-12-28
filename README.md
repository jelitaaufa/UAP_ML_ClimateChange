# ClimaScan
### Climate Change Topic Classification Using BiLSTM and DistilBERT with LIME Explanations

Final assignment (UAP), Machine Learning, University of Muhammadiyah Malang.

**Contents:** [Overview](#overview) · [Dataset](#dataset) · [Models](#models) · [Results](#results-and-analysis) · [Features](#web-features) · [Installation](#installation) · [Structure](#project-structure) · [Live Demo](#live-demo)

## Overview
Climate change is discussed in many kinds of text, often without being named. Keyword search can miss those sentences, or wrongly match phrases such as "political climate". This project classifies English sentences as climate-related (1) or not (0), compares two deep learning models, and serves them in a Flask web app with explanations.

## Dataset
[ClimaText]([https://www.sustainablefinance.uzh.ch/en/research/climate-fever/climatext.html](https://huggingface.co/datasets/eci-io/climate-evaluation/tree/main/ClimaText)) (Varini et al., 2020), Wiki-Doc files.

| Split | Label 0 | Label 1 | Total |
|---|---|---|---|
| Train | 57,925 | 57,922 | 115,847 |
| Dev | 1,809 | 1,809 | 3,618 |
| Test | 1,913 | 1,913 | 3,826 |

Classes are balanced. The median sentence length is 18 words (label 0) and 21 words (label 1), and only 0.5% of train sentences exceed 64 words. Duplicate train sentences, and train sentences also found in dev or test, are removed before training. No augmentation is used. See `eda.ipynb`.

![Label distribution](static/eda_label.png)
![Sentence length](static/eda_panjang.png)
![Frequent words](static/eda_kata.png)

## Models

**BiLSTM (trained from scratch)**
```
Tokens (64) -> Embedding(128) -> Bidirectional LSTM(128) -> Dropout(0.4) -> Linear(2)
```
Vocabulary up to 30,000 words, batch 128, learning rate 1e-3, 3 epochs.

**DistilBERT (transfer learning)**
```
Tokens (96) -> distilbert-base-uncased -> Classification head (2)
```
Fine-tuned with batch 32, learning rate 2e-5, 1 epoch.

Both use AdamW and cross-entropy loss. The checkpoint with the best dev macro F1 is evaluated on the test set.

## Results and Analysis

| Model | Accuracy | Precision | Recall | F1 (macro) |
|---|---|---|---|---|
| BiLSTM | 82.17% | 82.70% | 82.17% | 82.10% |
| **DistilBERT** | **89.60%** | **89.60%** | **89.60%** | **89.60%** |

![Model comparison](static/comparison.png)

### Per class

| Model | Class | Precision | Recall | F1 |
|---|---|---|---|---|
| BiLSTM | Not climate | 78.56% | 88.50% | 83.23% |
| BiLSTM | Climate | 86.83% | 75.85% | 80.97% |
| DistilBERT | Not climate | 89.27% | 90.02% | 89.64% |
| DistilBERT | Climate | 89.93% | 89.18% | 89.55% |

### Confusion matrices

| BiLSTM | DistilBERT |
|---|---|
| ![BiLSTM](static/cm_BiLSTM.png) | ![DistilBERT](static/cm_DistilBERT.png) |

### Error analysis

| Model | False positives | False negatives | Total errors |
|---|---|---|---|
| BiLSTM | 220 | 462 | 682 |
| DistilBERT | 191 | 207 | 398 |

- DistilBERT makes about 42% fewer errors than BiLSTM.
- BiLSTM misses climate sentences about twice as often as it raises false alarms, so its climate recall is low (75.85%).
- DistilBERT's errors are nearly balanced between the two classes.
- A likely reason for the gap is that DistilBERT starts with pretrained language knowledge and uses context through self-attention.

**Limitation.** Wiki-Doc labels are assigned per article, not per sentence, so some sentences labelled 1 are not about climate change.

## Web Features
- Analyze one sentence or a short paragraph, with scores from both models.
- LIME word explanations for each sentence.
- Model performance view and dataset browser with search and filters.
- Shuffled example sentences and CSV export.

## Installation
Requires Python 3.10 or higher.

```bash
git clone https://github.com/jelitaaufa/UAP_ML_ClimateChange.git
cd UAP_ML_ClimateChange
pip install pdm
pdm install
pdm run python train.py --lstm-epochs 3 --bert-epochs 1
pdm run python app.py
```
Open http://localhost:7860.

The DistilBERT weights exceed GitHub's file size limit, so training is needed to recreate them (several hours on a CPU).

## Project Structure
```
app.py                   Flask server
common.py                preprocessing, BiLSTM, model loading
train.py                 training and evaluation
climascan_training.ipynb training notebook
eda.ipynb                exploratory data analysis
templates/index.html     web interface
static/                  plots
artifacts/               BiLSTM weights, vocabulary, metrics
data/                    ClimaText Wiki-Doc files
pyproject.toml           PDM dependencies
```

## Live Demo
[Open ClimaScan](https://structure-sunday-donor-illinois.trycloudflare.com)

This is a temporary Cloudflare Tunnel link. It works only while the host laptop is running the app.

## Author
Jelita Aufa

## Reference
Varini, F. S., Boyd-Graber, J., Ciaramita, M., & Leippold, M. (2020). *ClimaText: A Dataset for Climate Change Topic Detection.*
