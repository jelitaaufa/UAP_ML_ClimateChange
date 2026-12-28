import json, re
import pandas as pd
from flask import Flask, jsonify, render_template, request
from lime.lime_text import LimeTextExplainer
from common import ART, load_predictors

app = Flask(__name__)
models = load_predictors()
metrics = json.loads((ART / "metrics.json").read_text())
explainer = LimeTextExplainer(class_names=["Bukan iklim", "Iklim"], random_state=42)

def body():
    data = request.get_json(silent=True) or {}
    return data, str(data.get("text", "")).strip()[:5000]

@app.get("/")
def index():
    return render_template("index.html", metrics=metrics)

@app.post("/analyze")
def analyze():
    _, text = body()
    sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", text) if len(s.split()) >= 3][:30]
    if not sents:
        return jsonify(error="Masukkan minimal 3 kata dalam bahasa Inggris."), 400
    probs = {n: f(sents)[:, 1].tolist() for n, f in models.items()}
    return jsonify(sentences=[{"text": s, **{n: p[i] for n, p in probs.items()}} for i, s in enumerate(sents)])

@app.post("/explain")
def explain():
    data, text = body()
    name = data.get("model")
    if name not in models or not text:
        return jsonify(error="Permintaan tidak valid."), 400
    exp = explainer.explain_instance(text, models[name], num_features=8, num_samples=300)
    return jsonify(words=exp.as_list())

DATA = {n: pd.read_csv(ART.parent / "data" / f"Wiki-Doc-{n}.tsv", sep="\t")[["title", "sentence", "label"]].fillna("")
        for n in ["Train", "Dev", "Test"]}

@app.get("/dataset")
def dataset():
    df = DATA.get(request.args.get("split"), DATA["Train"])
    label, q = request.args.get("label", ""), request.args.get("q", "").strip()[:100]
    if label in ("0", "1"):
        df = df[df.label == int(label)]
    if q:
        df = df[df.sentence.str.contains(q, case=False, regex=False)]
    pages = max((len(df) + 9) // 10, 1)
    page = min(max(request.args.get("page", 1, type=int), 1), pages)
    return jsonify(total=len(df), page=page, pages=pages, rows=df.iloc[(page - 1) * 10:page * 10].to_dict("records"))

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=7860)