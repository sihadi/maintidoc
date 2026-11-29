FROM python:3.12-slim

# OCR local (français + anglais), décodage vidéo/audio, dépendances OpenCV
RUN apt-get update && apt-get install -y --no-install-recommends \
        tesseract-ocr tesseract-ocr-fra tesseract-ocr-eng ffmpeg libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
ENV PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 HF_HOME=/models/hf
COPY pyproject.toml README.md ./
COPY src ./src
RUN pip install --upgrade pip \
    && pip install --index-url https://download.pytorch.org/whl/cpu "torch==2.6.0" \
    && pip install ".[dev]"
COPY prompts ./prompts
COPY config ./config
COPY eval ./eval
COPY scripts ./scripts
COPY finetuning ./finetuning
COPY tests ./tests
COPY data/mcp_seed.json ./data/mcp_seed.json

RUN useradd --create-home maintidoc && chown -R maintidoc /app
USER maintidoc
EXPOSE 8000
CMD ["uvicorn", "maintidoc.api.main:app", "--host", "0.0.0.0", "--port", "8000"]
