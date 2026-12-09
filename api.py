"""Web backend (FastAPI). iOS uygulaması ve tarayıcı istemcileri bunu kullanır.

Çalıştırma:
  CHECKPOINT=weights/best.pt python -m uvicorn api:app --host 0.0.0.0 --port 8000
İsteğe bağlı: API_KEY=gizli  (istemci X-API-Key başlığı göndermeli), DEVICE=auto|cpu|cuda|mps
"""
import io
import os
import threading
from pathlib import Path

from fastapi import Depends, FastAPI, File, Header, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image, ImageOps

from class_info import DISCLAIMER, info, risk_label
from inference import analyze, load_checkpoint, png_b64
from pipeline import device_for

CHECKPOINT = Path(os.environ.get('CHECKPOINT', 'weights/best.pt'))
API_KEY = os.environ.get('API_KEY')
MAX_BYTES = 12 * 1024 * 1024

app = FastAPI(title='Cilt Lezyonu Analizi API', version='1.0')
app.add_middleware(CORSMiddleware, allow_origins=['*'], allow_methods=['*'], allow_headers=['*'])
state, lock = {}, threading.Lock()


@app.on_event('startup')
def startup():
    if not CHECKPOINT.is_file():
        raise RuntimeError(f'Checkpoint bulunamadı: {CHECKPOINT}. CHECKPOINT ortam değişkenini ayarlayın.')
    device = device_for(os.environ.get('DEVICE', 'auto'))
    model, name, classes, preprocess, transform = load_checkpoint(CHECKPOINT, device)
    state.update(device=device, model=model, name=name, classes=classes, preprocess=preprocess, transform=transform)


def auth(x_api_key: str | None = Header(default=None)):
    if API_KEY and x_api_key != API_KEY:
        raise HTTPException(401, 'Geçersiz API anahtarı.')


async def read_image(file: UploadFile):
    data = await file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, 'Dosya 12 MB sınırını aşıyor.')
    try:
        return ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert('RGB')
    except Exception:
        raise HTTPException(400, 'Geçerli bir görüntü dosyası değil.')


def describe(classes, scores):
    rows = [dict(code=c, name=info(c)['tr'], risk=risk_label(c), score=s) for c, s in zip(classes, scores)]
    best = max(rows, key=lambda r: r['score'])
    return rows, best


@app.get('/health')
def health():
    return dict(status='ok', model=state['name'], device=str(state['device']), classes=state['classes'])


@app.get('/classes', dependencies=[Depends(auth)])
def classes():
    return [dict(code=c, name=info(c)['tr'], name_en=info(c)['en'], risk=risk_label(c), note=info(c)['note']) for c in state['classes']]


@app.post('/predict', dependencies=[Depends(auth)])
async def predict(file: UploadFile = File(...)):
    image = await read_image(file)
    with lock:
        scores, *_ = analyze(state['model'], state['transform'], state['device'], image, state['preprocess'], with_cam=False, target=None)
    rows, best = describe(state['classes'], scores)
    return dict(model=state['name'], prediction=best, scores=rows, disclaimer=DISCLAIMER)


@app.post('/gradcam', dependencies=[Depends(auth)])
async def gradcam(file: UploadFile = File(...), target: str | None = None):
    image = await read_image(file)
    if target is not None and target not in state['classes']:
        raise HTTPException(400, f'target şunlardan biri olmalı: {", ".join(state["classes"])}')
    idx = state['classes'].index(target) if target else None
    with lock:
        scores, tgt, heat, overlay = analyze(state['model'], state['transform'], state['device'], image, state['preprocess'], with_cam=True, target=idx)
    rows, best = describe(state['classes'], scores)
    return dict(model=state['name'], prediction=best, scores=rows, target=state['classes'][tgt],
                heatmap_png=png_b64(heat), overlay_png=png_b64(overlay), original_png=png_b64(image), disclaimer=DISCLAIMER)
