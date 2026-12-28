import json, re
from pathlib import Path
import torch
from torch import nn
from transformers import AutoTokenizer, AutoModelForSequenceClassification

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
ART = Path(__file__).parent / "artifacts"

def tokenize(text):
    return re.findall(r"[a-z0-9]+", str(text).lower())

def encode(texts, vocab, max_len=64):
    rows = []
    for t in texts:
        ids = [vocab.get(w, 1) for w in tokenize(t)][:max_len] or [1]
        rows.append(ids + [0] * (max_len - len(ids)))
    return torch.tensor(rows)

class BiLSTM(nn.Module):
    def __init__(self, vocab_size, emb=128, hidden=128):
        super().__init__()
        self.emb = nn.Embedding(vocab_size, emb, padding_idx=0)
        self.lstm = nn.LSTM(emb, hidden, batch_first=True, bidirectional=True)
        self.drop = nn.Dropout(0.4)
        self.fc = nn.Linear(hidden * 2, 2)

    def forward(self, x):
        lengths = (x != 0).sum(1).cpu()
        packed = nn.utils.rnn.pack_padded_sequence(
            self.emb(x), lengths, batch_first=True, enforce_sorted=False)
        _, (h, _) = self.lstm(packed)
        return self.fc(self.drop(torch.cat([h[-2], h[-1]], 1)))

def load_predictors():
    """Return {name: function(list_of_text) -> array [n, 2]}."""
    vocab = json.loads((ART / "vocab.json").read_text())
    lstm = BiLSTM(len(vocab) + 2)
    lstm.load_state_dict(torch.load(ART / "bilstm.pt", map_location=DEVICE))
    lstm.to(DEVICE).eval()
    tok = AutoTokenizer.from_pretrained(ART / "distilbert")
    bert = AutoModelForSequenceClassification.from_pretrained(ART / "distilbert").to(DEVICE).eval()

    @torch.no_grad()
    def p_lstm(texts):
        out = [lstm(encode(texts[i:i+64], vocab).to(DEVICE)).softmax(1).cpu()
               for i in range(0, len(texts), 64)]
        return torch.cat(out).numpy()

    @torch.no_grad()
    def p_bert(texts):
        out = []
        for i in range(0, len(texts), 32):
            enc = tok(list(texts[i:i+32]), truncation=True, max_length=96,
                      padding=True, return_tensors="pt").to(DEVICE)
            out.append(bert(**enc).logits.softmax(1).cpu())
        return torch.cat(out).numpy()

    return {"BiLSTM": p_lstm, "DistilBERT": p_bert}
