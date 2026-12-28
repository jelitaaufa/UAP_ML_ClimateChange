FROM python:3.11-slim
WORKDIR /app
RUN pip install --no-cache-dir torch --index-url https://download.pytorch.org/whl/cpu
COPY pyproject.toml .
RUN pip install --no-cache-dir "transformers>=4.40,<5" pandas numpy scikit-learn matplotlib lime flask gunicorn
COPY . .
CMD ["gunicorn", "-b", "0.0.0.0:7860", "-w", "1", "--timeout", "180", "app:app"]
