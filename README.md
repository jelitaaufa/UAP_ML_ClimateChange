# ClimaScan: Deteksi Topik Perubahan Iklim

## Deskripsi
Perubahan iklim dibahas di banyak teks, sering secara implisit. Proyek ini mengklasifikasikan kalimat bahasa Inggris (iklim / bukan) dan membandingkan BiLSTM dengan DistilBERT.

## Dataset
ClimaText (Varini dkk., 2020): https://www.sustainablefinance.uzh.ch/en/research/climate-fever/climatext.html

| Split | Baris |
|---|---|
| Train | 115.847 |
| Dev | 3.618 |
| Test | 3.826 |
| Total | 123.291 |

Duplikat dan kalimat train yang muncul di dev/test dibuang saat training. Tanpa augmentasi.
**Keterbatasan:** label diberikan per dokumen, sehingga tidak semua kalimat berlabel 1 benar-benar membahas iklim.

## Instalasi
```bash
pip install pdm
pdm install
pdm run python train.py   # butuh GPU, disarankan Google Colab
pdm run python app.py     # http://localhost:7860
```

## Model
- **BiLSTM:** embedding 128, LSTM dua arah 128 unit, dropout 0.4. Baseline yang dilatih dari nol.
- **DistilBERT:** fine-tuning `distilbert-base-uncased`, learning rate 2e-5.

Model terbaik dipilih berdasarkan macro F1 di dev, lalu dievaluasi di test.

## Hasil dan Analisis
_Isi dari `artifacts/metrics.json` setelah training._

![Perbandingan](static/comparison.png)
![CM BiLSTM](static/cm_BiLSTM.png)
![CM DistilBERT](static/cm_DistilBERT.png)

## Live Demo
_Isi link setelah deploy._
