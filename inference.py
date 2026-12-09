"""Qt'ye bağlı olmayan çıkarım yardımcıları (masaüstü uygulaması ve web API ortak kullanır)."""
import base64
import io

import numpy as np
import torch
from matplotlib import colormaps
from PIL import Image

from grad_cam import explain
from pipeline import load_model, make_transform


def load_checkpoint(path, device):
    model, checkpoint = load_model(path, device)
    preprocess = checkpoint['preprocess']
    return model, checkpoint['model'], checkpoint['classes'], preprocess, make_transform(preprocess)


def analyze(model, transform, device, image, preprocess, *, with_cam, target):
    """(skorlar, hedef_idx, ısı_haritası_RGB, bindirme_RGB) döner."""
    tensor = transform(image).unsqueeze(0).to(device)
    with torch.inference_mode():
        scores = model(tensor)[0].float().softmax(dim=0).cpu().tolist()
    if not np.isfinite(scores).all():
        raise ValueError('Model sonlu sınıf skorları üretmedi.')
    if not with_cam:
        return scores, None, None, None
    if not callable(getattr(model, 'forward_features', None)) or not callable(getattr(model, 'forward_head', None)):
        raise ValueError('Bu model Grad-CAM için uzamsal CNN özellikleri sağlamıyor.')
    heat, _, _, target = explain(model, tensor.requires_grad_(), image.size, preprocess, target)
    if not np.isfinite(heat).all():
        raise ValueError('Grad-CAM sonlu bir ısı haritası üretmedi.')
    heat = np.clip(heat, 0, 1)
    colors = colormaps['inferno'](heat, bytes=True)[..., :3]
    color_image = Image.fromarray(colors)
    alpha = Image.fromarray(np.rint(heat * 0.65 * 255).astype(np.uint8))
    overlay = Image.composite(color_image, image, alpha)
    return scores, target, color_image, overlay


def png_b64(image, max_side=640):
    image = image.copy()
    image.thumbnail((max_side, max_side))
    buffer = io.BytesIO()
    image.save(buffer, format='PNG')
    return base64.b64encode(buffer.getvalue()).decode('ascii')
