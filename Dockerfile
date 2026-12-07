FROM python:3.12-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
WORKDIR /srv
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY app ./app
COPY data/index ./data/index
# Run as a non-root user: a compromised process gets fewer privileges.
RUN useradd --create-home appuser
USER appuser
# Cloud Run sets $PORT; default 8080 for local runs.
CMD exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8080}
