import argparse
import copy
import gc
import sys
from pathlib import Path

import torch

from pipeline import MODEL_NAMES, model_key
from train import add_train_args, train

DEFAULT_TRIO = ['densenet121', 'resnet50', 'convnext_tiny']


def clear_memory():
    gc.collect()
    if torch.backends.mps.is_available():
        torch.mps.empty_cache()
    elif torch.cuda.is_available():
        torch.cuda.empty_cache()


def find_latest_checkpoint(output_dir: Path, model_name: str):
    train_root = output_dir / 'train'
    if not train_root.is_dir():
        return None
    prefix = f'{model_key(model_name)}_'
    candidates = sorted(
        (d / 'best.pt' for d in train_root.iterdir() if d.is_dir() and d.name.startswith(prefix) and (d / 'best.pt').is_file()),
        key=lambda p: p.parent.name,
    )
    return candidates[-1] if candidates else None


def main():
    parser = argparse.ArgumentParser(description='Aynı ayarlarla birden fazla timm modeli eğit.')
    add_train_args(parser)
    parser.add_argument(
        '--models',
        nargs='+',
        default=DEFAULT_TRIO,
        help='Varsayılan: densenet121 resnet50 convnext_tiny.',
    )
    parser.add_argument(
        '--auto-resume',
        action=argparse.BooleanOptionalAction,
        default=True,
        help='Modelin output/train altında best.pt kaydı varsa sıfırdan başlamak yerine oradan devam eder.',
    )
    parser.add_argument(
        '--resume-lr',
        type=float,
        default=1e-4,
        help='Checkpoint üzerinden devam edilirken kullanılacak öğrenme oranı (varsayılan 1e-4).',
    )
    args = parser.parse_args()
    failures = []

    amp_aktif = getattr(args, 'amp', False) or getattr(args, 'fp16', False)
    print(f'Eğitim ayarları -> AMP/FP16: {"Açık" if amp_aktif else "Kapalı"} | Batch Size: {args.batch_size}', flush=True)

    for model in dict.fromkeys(args.models):
        run_args = copy.copy(args)
        if run_args.resume is None and run_args.auto_resume:
            latest_ckpt = find_latest_checkpoint(run_args.output, model)
            if latest_ckpt is not None:
                run_args.resume = latest_ckpt
                if run_args.lr is None:
                    run_args.lr = run_args.resume_lr
                print(f'[{model}] Mevcut checkpoint bulundu, devam ediliyor: {latest_ckpt}', flush=True)
            else:
                print(f'[{model}] Checkpoint bulunamadı, sıfırdan (1..{run_args.epochs}) başlıyor.', flush=True)

        try:
            train(run_args, model)
        except Exception as error:
            failures.append(model)
            print(f'Hata [{model}]: {error}', file=sys.stderr, flush=True)
        finally:
            clear_memory()

    if failures:
        parser.exit(1, f'Eğitilemeyen modeller: {", ".join(failures)}\n')


if __name__ == '__main__':
    main()