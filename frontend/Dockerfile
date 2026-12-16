# Image de l'interface Streamlit : elle appelle l'API (FETOVISION_API_URL), sans modèle ni base.
# Construite depuis frontend/ (docker compose s'en charge) ; versions de frontend/requirements.txt.
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    FETOVISION_API_URL=http://backend:8000 \
    FETOVISION_DATA_DIR=/data \
    FETOVISION_AUTOMATION_DIR=/automation/n8n

WORKDIR /app
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt \
    && useradd --create-home --uid 10001 fetovision

COPY .streamlit ./.streamlit
COPY static ./static
COPY fetovision_ui ./fetovision_ui
COPY views ./views
COPY streamlit_app.py ./

USER fetovision
EXPOSE 8501
HEALTHCHECK --interval=10s --timeout=3s --start-period=10s --retries=5 \
    CMD ["python", "-c", "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8501/_stcore/health', timeout=2)"]
CMD ["streamlit", "run", "streamlit_app.py", "--server.address=0.0.0.0", "--server.port=8501"]
