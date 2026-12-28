FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/home/atlas/.cache/huggingface

WORKDIR /srv

COPY requirements.txt .

RUN pip install --no-cache-dir torch \
    --index-url https://download.pytorch.org/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt \
    && useradd -m -u 10001 atlas \
    && mkdir -p /home/atlas/.cache/huggingface \
    && chown -R atlas:atlas /home/atlas

COPY app ./app
COPY worker ./worker
COPY infra ./infra
COPY scripts ./scripts

USER atlas

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers"]