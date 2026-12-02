# One image, two entry points:
#   API (default):  docker run -p 8000:8000 tsr
#   UI:             docker run -p 8501:8501 tsr streamlit run app/streamlit_app.py --server.port 8501 --server.address 0.0.0.0
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1
RUN apt-get update && apt-get install -y --no-install-recommends libglib2.0-0 libgl1 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY requirements.txt .
RUN pip install -r requirements.txt

COPY src ./src
COPY api ./api
COPY app ./app
COPY models/best_model.pt ./models/best_model.pt
COPY reports ./reports

RUN useradd -m appuser && chown -R appuser /app
USER appuser

ENV TSR_MODEL_PATH=/app/models/best_model.pt PORT=8000
EXPOSE 8000 8501
HEALTHCHECK --interval=30s --timeout=5s CMD python -c "import urllib.request,os;urllib.request.urlopen(f'http://localhost:{os.environ.get(\"PORT\",8000)}/health')" || exit 1
CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT}"]
