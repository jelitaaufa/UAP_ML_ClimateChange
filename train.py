import argparse, json, random
from collections import Counter
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, ConfusionMatrixDisplay, f1_score
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification, get_linear_schedule_with_warmup
from common import *

ap = argparse.ArgumentParser()
ap.add_argument("--bert-name", default="distilbert-base-uncased")
ap.add_argument("--limit", type=int, default=0, help="subset kecil untuk uji cepat")
ap.add_argument("--lstm-epochs", type=int, default=5)
ap.add_argument("--bert-epochs", type=int, default=2)
args = ap.parse_args()
random.seed(42); np.random.seed(42); torch.manual_seed(42)
ART.mkdir(exist_ok=True); Path("static").mkdir(exist_ok=True)

def read(name):
    return pd.read_csv(f"data/Wiki-Doc-{name}.tsv", sep="\t")[["sentence", "label"]].dropna()

train, dev, test = read("Train"), read("Dev"), read("Test")
# cegah duplikat dan kebocoran data
train = train.drop_duplicates("sentence")
train = train[~train.sentence.isin(set(dev.sentence) | set(test.sentence))]
if args.limit:
    train, dev, test = (d.sample(min(args.limit, len(d)), random_state=42) for d in (train, dev, test))
print("train/dev/test:", len(train), len(dev), len(test))

def fit(name, model, collate, forward, epochs, lr, batch, save):
    loader = DataLoader(list(zip(train.sentence, train.label)), batch_size=batch, shuffle=True, collate_fn=collate)
    opt = torch.optim.AdamW(model.parameters(), lr=lr)
    sch = get_linear_schedule_with_warmup(opt, len(loader) * epochs // 10, len(loader) * epochs)
    loss_fn = torch.nn.CrossEntropyLoss()
    best = -1
    def predict(df):
        model.eval(); out = []
        with torch.no_grad():
            for x, _ in DataLoader(list(zip(df.sentence, df.label)), batch_size=64, collate_fn=collate):
                out += forward(model, x).argmax(1).tolist()
        return out
    for ep in range(epochs):
        model.train(); total = 0
        for x, y in loader:
            opt.zero_grad()
            loss = loss_fn(forward(model, x), y.to(DEVICE))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sch.step(); total += loss.item()
        score = f1_score(dev.label, predict(dev), average="macro")
        print(f"{name} epoch {ep+1} loss {total/len(loader):.4f} dev_f1 {score:.4f}")
        if score > best:
            best = score; save(model)
            pred = predict(test)  # test memakai model terbaik menurut dev
    p, r, f, _ = precision_recall_fscore_support(test.label, pred, average="macro", zero_division=0)
    ConfusionMatrixDisplay.from_predictions(test.label, pred, labels=[0, 1], display_labels=["Bukan iklim", "Iklim"])
    plt.title(name); plt.savefig(f"static/cm_{name}.png", bbox_inches="tight"); plt.close()
    return {"accuracy": accuracy_score(test.label, pred), "precision": p, "recall": r, "f1": f}

count = Counter(w for s in train.sentence for w in tokenize(s))
vocab = {w: i + 2 for i, (w, c) in enumerate(count.most_common(30000)) if c >= 2}
(ART / "vocab.json").write_text(json.dumps(vocab))

def col_lstm(b):
    s, y = zip(*b)
    return encode(s, vocab), torch.tensor(y)

results = {"BiLSTM": fit("BiLSTM", BiLSTM(len(vocab) + 2).to(DEVICE), col_lstm,
    lambda m, x: m(x.to(DEVICE)), args.lstm_epochs, 1e-3, 128,
    lambda m: torch.save(m.state_dict(), ART / "bilstm.pt"))}

tok = AutoTokenizer.from_pretrained(args.bert_name)
def col_bert(b):
    s, y = zip(*b)
    return tok(list(s), truncation=True, max_length=96, padding=True, return_tensors="pt"), torch.tensor(y)
def save_bert(m):
    m.save_pretrained(ART / "distilbert"); tok.save_pretrained(ART / "distilbert")

bert = AutoModelForSequenceClassification.from_pretrained(args.bert_name, num_labels=2).to(DEVICE)
results["DistilBERT"] = fit("DistilBERT", bert, col_bert,
    lambda m, x: m(**x.to(DEVICE)).logits, args.bert_epochs, 2e-5, 32, save_bert)

(ART / "metrics.json").write_text(json.dumps(results, indent=2))
table = pd.DataFrame(results).T
table.plot.bar(rot=0, ylim=(0, 1), figsize=(8, 4)); plt.legend(loc="lower right")
plt.savefig("static/comparison.png", bbox_inches="tight")
print(table.round(4))
