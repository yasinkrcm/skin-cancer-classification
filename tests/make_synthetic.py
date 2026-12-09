"""Hızlı duman testi için sahte HAM10000 benzeri veri üretir:  python tests/make_synthetic.py skin-cancer-demo"""
import random
import sys
from pathlib import Path

import pandas as pd
from PIL import Image, ImageDraw

out = Path(sys.argv[1] if len(sys.argv) > 1 else 'skin-cancer-demo')
rng = random.Random(0)
classes, weights = ['akiec', 'bcc', 'bkl', 'df', 'mel', 'nv', 'vasc'], [8, 10, 12, 4, 12, 40, 4]
for part in (1, 2):
    (out / f'HAM10000_images_part_{part}').mkdir(parents=True, exist_ok=True)
rows, n = [], 0
for index, (cls, k) in enumerate(zip(classes, weights)):
    for lesion in range(k * 6):
        for _ in range(rng.choice([1, 1, 2, 3])):
            n += 1
            image = Image.new('RGB', (100, 75), (200, 170, 150))
            ImageDraw.Draw(image).ellipse((20 + index * 3, 15, 70, 60), fill=tuple((40 + 30 * index + rng.randint(-10, 10)) % 256 for _ in range(3)))
            image.save(out / f'HAM10000_images_part_{1 + n % 2}' / f'ISIC_{n:07d}.jpg')
            rows.append(dict(lesion_id=f'HAM_{cls}_{lesion}', image_id=f'ISIC_{n:07d}', dx=cls, dx_type='histo',
                             age=rng.randint(20, 80), sex=rng.choice(['male', 'female']), localization=rng.choice(['back', 'face', 'foot'])))
pd.DataFrame(rows).to_csv(out / 'HAM10000_metadata.csv', index=False)
print(f'{len(rows)} sahte görüntü: {out}')
