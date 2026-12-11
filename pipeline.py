import argparse
import random
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import timm
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from image_files import class_dirs, iter_scans, open_rgb

MODEL_NAMES = (
    'resnet18', 'resnet50', 'resnet101',
    'densenet121', 'densenet161', 'densenet169', 'densenet201', 'densenet264d',
    'convnext_tiny', 'convnext_small', 'convnext_base',
    'inception_v3', 'inception_v4', 'inception_next_tiny',
    'efficientnet_b0', 'efficientnet_b2', 'efficientnet_b3', 'tf_efficientnetv2_s',
)


def positive_int(text):
    n = int(text)
    if n < 1:
        raise argparse.ArgumentTypeError('Değer en az 1 olmalı.')
    return n


def nonnegative_int(text):
    n = int(text)
    if n < 0:
        raise argparse.ArgumentTypeError('Değer negatif olamaz.')
    return n


def device_for(name):
    if name == 'auto':
        if torch.cuda.is_available():
            return torch.device('cuda')
        if torch.backends.mps.is_available():
            return torch.device('mps')
        return torch.device('cpu')
    device = torch.device(name)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA bulunamadı. PyTorch CUDA kurulumunu kontrol edin veya --device cpu seçin.')
    if device.type == 'mps' and not torch.backends.mps.is_available():
        raise ValueError('MPS bulunamadı. --device cpu seçebilirsiniz.')
    return device


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def read_classes(root):
    if not root.is_dir():
        raise ValueError(f'Veri bölümü bulunamadı: {root}')
    return [path.name for path in class_dirs(root)]


def timestamp():
    return datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S_%fZ')


def model_key(name):
    return ''.join(c if c.isalnum() or c in '._-' else '_' for c in name)


def make_model(name, n_classes, pretrained=False, drop_rate=0.3, drop_path_rate=0.2):
    if not timm.is_model(name):
        raise ValueError(f'timm model adı tanınmadı: {name}')
    kwargs = dict(pretrained=pretrained, num_classes=n_classes, drop_rate=drop_rate)
    if pretrained and drop_path_rate > 0:
        try:
            return timm.create_model(name, drop_path_rate=drop_path_rate, **kwargs)
        except TypeError as error:
            if 'drop_path_rate' not in str(error):
                raise
    return timm.create_model(name, **kwargs)


def preprocessing_config(model, image_size):
    config = timm.data.resolve_model_data_config(model)
    return {
        'image_size': image_size,
        'mean': list(config['mean']),
        'std': list(config['std']),
        'interpolation': config['interpolation'],
    }


def letterbox_geometry(width, height, size):
    scale = min(size / width, size / height)
    new_width = min(size, max(1, round(width * scale)))
    new_height = min(size, max(1, round(height * scale)))
    return (size - new_width) // 2, (size - new_height) // 2, new_width, new_height


class Letterbox:
    def __init__(self, size, interpolation):
        self.size = size
        self.resample = getattr(Image.Resampling, interpolation.upper(), Image.Resampling.BILINEAR)

    def __call__(self, image):
        left, top, width, height = letterbox_geometry(*image.size, self.size)
        padded = Image.new('RGB', (self.size, self.size))
        padded.paste(image.resize((width, height), self.resample), (left, top))
        return padded


class AlbumentationsAugmentation:
    def __init__(self, seed, image_size=224):
        try:
            import albumentations as A
            import cv2
            cv2.setNumThreads(0)
            cv2.ocl.setUseOpenCL(False)
        except ImportError as error:
            raise RuntimeError('AlbumentationsX kurulumu için python -m pip install -r requirements.txt çalıştırın.') from error

        hole_min = max(8, round(image_size * 0.08))
        hole_max = max(hole_min + 1, round(image_size * 0.20))
        self.pipeline = A.Compose([
            A.HorizontalFlip(p=0.5),
            A.VerticalFlip(p=0.5),
            A.RandomRotate90(p=0.5),
            A.Affine(
                scale=(0.8, 1.25),
                translate_percent={'x': (-0.08, 0.08), 'y': (-0.08, 0.08)},
                rotate=(-45, 45),
                shear=(-8, 8),
                keep_ratio=True,
                border_mode=cv2.BORDER_REFLECT_101,
                p=0.75,
            ),
            A.ColorJitter(
                brightness_range=(0.75, 1.25),
                contrast_range=(0.75, 1.25),
                saturation_range=(0.75, 1.25),
                hue_range=(-0.05, 0.05),
                p=0.6,
            ),
            A.OneOf([
                A.GaussianBlur(blur_range=(3, 5), sigma_range=(0.2, 1.2), p=1.0),
                A.GaussNoise(std_range=(0.01, 0.04), p=1.0),
            ], p=0.3),
            A.CoarseDropout(
                num_holes_range=(1, 4),
                hole_height_range=(hole_min, hole_max),
                hole_width_range=(hole_min, hole_max),
                fill=0,
                p=0.5,
            ),
        ], seed=seed, strict=True, telemetry=False)
        self.version = A.__version__

    def __call__(self, image):
        return Image.fromarray(self.pipeline(image=np.asarray(image))['image'])


def make_transform(config, augmentation=None):
    operations = [
        Letterbox(config['image_size'], config['interpolation']),
        transforms.ToTensor(),
        transforms.Normalize(config['mean'], config['std']),
    ]
    if augmentation is not None:
        # Run augmentations after Letterbox so CoarseDropout and Affine operate at consistent image_size scale.
        operations.insert(1, augmentation)
    return transforms.Compose(operations)


class ScanDataset(Dataset):
    def __init__(self, root, classes, transform):
        self.root = Path(root)
        self.transform = transform
        if read_classes(self.root) != classes:
            raise ValueError(f'{self.root} sınıfları model/eğitim sınıflarıyla eşleşmiyor: {classes}')
        self.samples = []
        for label, name in enumerate(classes):
            images = list(iter_scans(self.root / name))
            if not images:
                raise ValueError(f'Sınıf klasöründe görüntü bulunamadı: {self.root / name}')
            self.samples.extend((path, label) for path in images)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        path, label = self.samples[index]
        return self.transform(open_rgb(path)), label, path.relative_to(self.root).as_posix()


def make_loader(dataset, batch_size, workers, device, shuffle=False, seed=42):
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, num_workers=workers,
        pin_memory=device.type == 'cuda', persistent_workers=workers > 0,
        generator=torch.Generator().manual_seed(seed),
    )


def add_inference_args(parser):
    parser.add_argument('--data', type=Path, default=Path('Dataset'))
    parser.add_argument('--output', type=Path, default=Path('output'))
    parser.add_argument('--split', choices=['validation', 'test'], default='test')
    parser.add_argument('--device', default='auto', help='auto, cpu, cuda, cuda:0 veya mps')


def load_model(path, device):
    checkpoint = torch.load(path, map_location='cpu', weights_only=True)
    model = make_model(checkpoint['model'], len(checkpoint['classes']))
    model.load_state_dict(checkpoint['state_dict'])
    return model.to(device).eval(), checkpoint


def add_example_args(parser):
    add_inference_args(parser)
    parser.add_argument('--checkpoint', required=True, type=Path)
    images = parser.add_mutually_exclusive_group()
    images.add_argument('--image', type=Path, help='Tek bir harici görüntü için isteğe bağlı yol.')
    images.add_argument('--all-images', action='store_true')
    parser.add_argument('--per-class', type=positive_int, default=5)
    parser.add_argument('--seed', type=nonnegative_int, default=42)


def example_paths(args, classes):
    if args.image is not None:
        return [(args.image, None, args.image.name)]
    root = args.data / args.split
    if read_classes(root) != classes:
        raise ValueError(f'{root} sınıfları checkpoint ile eşleşmiyor: {classes}')
    rng = random.Random(args.seed)
    samples = []
    for name in classes:
        paths = list(iter_scans(root / name))
        if not paths:
            raise ValueError(f'Sınıf klasöründe görüntü bulunamadı: {root / name}')
        chosen = paths if args.all_images else sorted(rng.sample(paths, min(args.per_class, len(paths))))
        samples.extend((path, name, path.relative_to(root).as_posix()) for path in chosen)
    return samples


def prediction_row(path, true_label, probabilities, classes):
    predicted = int(np.argmax(probabilities))
    return {
        'image': path, 'true_label': true_label, 'predicted_label': classes[predicted],
        'confidence': float(probabilities[predicted]),
        **{f'prob_{name}': float(prob) for name, prob in zip(classes, probabilities)},
    }