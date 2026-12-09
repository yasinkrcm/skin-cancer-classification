"""Kaggle cilt kanseri veri setinin düzenini otomatik tanır.

İki düzen desteklenir:
  1. Klasör düzeni: <kök>/<sınıf>/görüntü.jpg
  2. Metadata düzeni (HAM10000 gibi): bir CSV içinde görüntü adı + etiket (+ lesion_id/patient_id)
     ve görüntüler bir veya birden çok klasörde (ör. HAM10000_images_part_1, _part_2).
"""
import re
from pathlib import Path

import pandas as pd

from image_files import IMAGE_SUFFIXES

IMAGE_COLUMNS = ('image_id', 'image', 'image_name', 'img_id', 'isic_id', 'filename', 'file_name', 'file', 'path')
LABEL_COLUMNS = ('dx', 'diagnostic', 'label', 'diagnosis', 'class', 'target', 'category', 'dx_name')
GROUP_COLUMNS = ('patient_id', 'lesion_id', 'patient', 'patientid', 'case_id', 'subject_id')


def _pick(columns, candidates, requested=None):
    lowered = {c.lower(): c for c in columns}
    if requested:
        if requested not in columns:
            raise ValueError(f'CSV içinde "{requested}" sütunu yok. Sütunlar: {", ".join(columns)}')
        return requested
    for name in candidates:
        if name in lowered:
            return lowered[name]
    return None


def safe_label(text):
    return re.sub(r'[^\w.\-]+', '_', str(text).strip()).strip('_') or 'unknown'


def find_metadata(source, csv_path=None, image_col=None, label_col=None, group_col=None):
    """Uygun metadata CSV'sini bulur. Bulunamazsa None döner."""
    paths = [Path(csv_path)] if csv_path else sorted(Path(source).rglob('*.csv'))
    best = None
    for path in paths:
        try:
            head = pd.read_csv(path, nrows=5)
        except Exception:
            continue
        if len(head.columns) > 60:  # hmnist_28_28 gibi piksel CSV'leri
            continue
        try:
            image = _pick(head.columns, IMAGE_COLUMNS, image_col)
            label = _pick(head.columns, LABEL_COLUMNS, label_col)
        except ValueError:
            continue
        if image and label:
            rows = sum(1 for _ in path.open('rb'))
            if best is None or rows > best['rows']:
                best = dict(path=path, rows=rows, image=image, label=label,
                            group=_pick(head.columns, GROUP_COLUMNS, group_col))
    return best


def index_images(source):
    """stem (küçük harf) -> dosya yolu. Maskeler ve gizli dosyalar atlanır."""
    index, clashes = {}, set()
    for path in sorted(Path(source).rglob('*')):
        if (path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES and not path.name.startswith('.')
                and '_mask' not in path.stem.lower() and 'segmentation' not in path.stem.lower()):
            key = path.stem.lower()
            if key in index:
                clashes.add(key)
            index.setdefault(key, path)
    return index, clashes


def load_table(source, meta):
    """Metadata tablosunu okur ve görüntü yollarını ekler.

    Dönen DataFrame sütunları: image_id, label, group, path (+ orijinal tüm sütunlar).
    Ayrıca (tablo, eksik_görüntü_sayısı) döner.
    """
    frame = pd.read_csv(meta['path'])
    index, clashes = index_images(source)
    frame = frame.copy()
    frame['image_id'] = frame[meta['image']].astype(str).map(lambda value: Path(value).stem)
    frame['label'] = frame[meta['label']].astype(str).str.strip()
    frame['group'] = frame[meta['group']].astype(str) if meta['group'] else frame['image_id']
    frame['path'] = frame['image_id'].str.lower().map(index)
    missing = int(frame['path'].isna().sum())
    frame = frame.dropna(subset=['path']).reset_index(drop=True)
    frame['path'] = frame['path'].map(Path)
    return frame, missing