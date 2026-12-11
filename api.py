"""Web backend (FastAPI). iOS uygulaması, web arayüzü ve tarayıcı istemcileri bunu kullanır.

Çalıştırma:
  python -m uvicorn api:app --host 0.0.0.0 --port 8000
İsteğe bağlı: API_KEY=gizli  (istemci X-API-Key başlığı göndermeli), DEVICE=auto|cpu|cuda|mps

Model seçimi: /predict ve /gradcam isteklerinde `model` parametresi
(densenet121 | densenet169 | densenet201). Ağırlıklar weights/ altında bulunur
ve ilk kullanımda yüklenir.
"""
import io
import os
import threading
from pathlib import Path

from fastapi import Depends, FastAPI, File, Header, HTTPException, Query, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from PIL import Image, ImageOps

from class_info import DISCLAIMER, info, risk_label
from inference import analyze, load_checkpoint, png_b64
from pipeline import device_for

ROOT = Path(__file__).resolve().parent
MODELS = {
    'densenet121': ROOT / 'weights' / 'densenet121.pt',
    'densenet169': ROOT / 'weights' / 'densenet169.pt',
    'densenet201': ROOT / 'weights' / 'densenet201.pt',
}
DEFAULT_MODEL = 'densenet121'
API_KEY = os.environ.get('API_KEY')
MAX_BYTES = 12 * 1024 * 1024

app = FastAPI(title='Cilt Lezyonu Analizi API', version='2.0')
app.add_middleware(CORSMiddleware, allow_origins=['*'], allow_methods=['*'], allow_headers=['*'])
state = {'device': None}
loaded, lock, load_lock = {}, threading.Lock(), threading.Lock()


@app.on_event('startup')
def startup():
    state['device'] = device_for(os.environ.get('DEVICE', 'auto'))


def auth(x_api_key: str | None = Header(default=None)):
    if API_KEY and x_api_key != API_KEY:
        raise HTTPException(401, 'Geçersiz API anahtarı.')


def get_model(name):
    entry = loaded.get(name)
    if entry is not None:
        return entry
    path = MODELS.get(name)
    if path is None or not path.is_file():
        raise HTTPException(404, f'Bilinmeyen veya eksik model: {name}')
    with load_lock:
        if name not in loaded:
            model, model_name, classes, preprocess, transform = load_checkpoint(path, state['device'])
            loaded[name] = dict(model=model, name=model_name, classes=classes, preprocess=preprocess, transform=transform)
    return loaded[name]


def resolve_model(model):
    name = model or DEFAULT_MODEL
    if name not in MODELS:
        raise HTTPException(400, f'model şunlardan biri olmalı: {", ".join(MODELS)}')
    return get_model(name)


async def read_image(file: UploadFile):
    data = await file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, 'Dosya 12 MB sınırını aşıyor.')
    try:
        return ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert('RGB')
    except Exception:
        raise HTTPException(400, 'Geçerli bir görüntü dosyası değil.')


def describe(classes, scores):
    rows = [dict(code=c, name=info(c)['tr'], risk=risk_label(c), score=s, note=info(c)['note'])
            for c, s in zip(classes, scores)]
    best = max(rows, key=lambda r: r['score'])
    return rows, best


@app.get('/', include_in_schema=False)
def index():
    return FileResponse(ROOT / 'web' / 'index.html')


@app.get('/health')
def health():
    return dict(status='ok', device=str(state['device']),
                models=[name for name, path in MODELS.items() if path.is_file()], classes=None)


@app.get('/models')
def models():
    return [dict(code=name, display=name.replace('densenet', 'DenseNet '),
                 available=path.is_file()) for name, path in MODELS.items()]


@app.get('/classes', dependencies=[Depends(auth)])
def classes(model: str = Query(DEFAULT_MODEL)):
    entry = resolve_model(model)
    return [dict(code=c, name=info(c)['tr'], name_en=info(c)['en'], risk=risk_label(c), note=info(c)['note'])
            for c in entry['classes']]


@app.post('/predict', dependencies=[Depends(auth)])
async def predict(file: UploadFile = File(...), model: str = Query(DEFAULT_MODEL)):
    entry = resolve_model(model)
    image = await read_image(file)
    with lock:
        scores, *_ = analyze(entry['model'], entry['transform'], state['device'], image,
                             entry['preprocess'], with_cam=False, target=None)
    rows, best = describe(entry['classes'], scores)
    return dict(model=entry['name'], prediction=best, scores=rows, original_png=png_b64(image), disclaimer=DISCLAIMER)


@app.post('/gradcam', dependencies=[Depends(auth)])
async def gradcam(file: UploadFile = File(...), model: str = Query(DEFAULT_MODEL), target: str | None = None):
    entry = resolve_model(model)
    image = await read_image(file)
    if target is not None and target not in entry['classes']:
        raise HTTPException(400, f'target şunlardan biri olmalı: {", ".join(entry["classes"])}')
    idx = entry['classes'].index(target) if target else None
    with lock:
        scores, tgt, heat, overlay = analyze(entry['model'], entry['transform'], state['device'], image,
                                             entry['preprocess'], with_cam=True, target=idx)
    rows, best = describe(entry['classes'], scores)
    return dict(model=entry['name'], prediction=best, scores=rows, target=entry['classes'][tgt],
                heatmap_png=png_b64(heat), overlay_png=png_b64(overlay), original_png=png_b64(image), disclaimer=DISCLAIMER)
