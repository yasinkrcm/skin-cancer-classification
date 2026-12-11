FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    DEVICE=cpu

WORKDIR /app

RUN pip install --no-cache-dir \
    --extra-index-url https://download.pytorch.org/whl/cpu \
    "torch>=2.5" "torchvision>=0.20" "timm>=1.0.31" "numpy>=2.0" \
    "Pillow>=10" "matplotlib>=3.8" \
    "fastapi>=0.115" "uvicorn>=0.30" "python-multipart>=0.0.9"

COPY api.py inference.py pipeline.py grad_cam.py class_info.py image_files.py ./
COPY web/ web/
COPY weights/ weights/

EXPOSE 8000
CMD ["python", "-m", "uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8000"]
