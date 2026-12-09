FROM python:3.12-slim

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY frontend/ frontend/

EXPOSE 8501
HEALTHCHECK CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:8501/_stcore/health')" || exit 1

# The pipeline loads model and scalers relative to the repository root.
CMD ["streamlit", "run", "frontend/bankruptcy_app.py", "--server.address=0.0.0.0", "--server.port=8501", "--server.headless=true"]
