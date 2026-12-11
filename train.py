import argparse
import csv
import math
import random
import sys
import time
from pathlib import Path

import numpy as np
import timm
import torch
from sklearn.metrics import f1_score, precision_recall_fscore_support

from pipeline import (
    MODEL_NAMES, AlbumentationsAugmentation, ScanDataset, device_for, make_loader, make_model, make_transform,
    model_key, nonnegative_int, positive_int, preprocessing_config, read_classes,
    seed_everything, timestamp,
)

LEARNING_RATES = {
    'sgd': (1e-3, 1e-2), 'adamw': (3e-4, 1e-3), 'adam': (1e-4, 1e-3), 'musgd': (1e-3, 1e-2),
}
HISTORY_COLUMNS = ['epoch', 'lr', 'train_loss', 'train_accuracy', 'train_macro_f1',
                   'val_loss', 'val_accuracy', 'val_macro_f1', 'epoch_seconds']


def add_train_args(parser):
    parser.add_argument('--data', type=Path, default=Path('Dataset'))
    parser.add_argument('--output', type=Path, default=Path('output'))
    parser.add_argument('--resume', type=Path, default=None,
                        help='Devam edilecek best.pt checkpoint yolu.')
    parser.add_argument('--epochs', type=positive_int, default=80)
    parser.add_argument('--batch-size', type=positive_int, default=32)
    parser.add_argument('--accum-steps', type=positive_int, default=1,
                        help='Gradyan biriktirme adımı (varsayılan 1, her batch için bir güncelleme).')
    parser.add_argument('--image-size', type=positive_int, default=224, help='Kare giriş boyutu, ör. 224 veya 384.')
    parser.add_argument('--optimizer', type=str.lower, choices=LEARNING_RATES, default='adamw')
    parser.add_argument('--lr', type=float, help='Boşsa optimizer ve transfer ayarına göre seçilir.')
    parser.add_argument('--backbone-lr-mult', type=float, default=0.1,
                        help='Transfer learning açıkken gövde (backbone) katmanları için LR çarpanı.')
    parser.add_argument('--weight-decay', type=float, default=5e-2)
    parser.add_argument('--drop-rate', type=float, default=0.4, help='Sınıflandırıcı öncesi dropout oranı.')
    parser.add_argument('--drop-path-rate', type=float, default=0.2, help='Stochastic depth (drop path) oranı.')
    parser.add_argument('--label-smoothing', type=float, default=0.1, help='CrossEntropy label smoothing değeri.')
    parser.add_argument('--warmup-epochs', type=nonnegative_int, default=3, help='Linear LR warmup epoch sayısı.')
    parser.add_argument('--freeze-backbone-epochs', type=nonnegative_int, default=2,
                        help='Transfer learning açıkken ilk N epoch yalnızca başlık katmanı eğitilir.')
    parser.add_argument('--mixup-alpha', type=float, default=0.2, help='Mixup Beta dağılım parametresi.')
    parser.add_argument('--cutmix-alpha', type=float, default=1.0, help='CutMix Beta dağılım parametresi.')
    parser.add_argument('--mixup-prob', type=float, default=0.5,
                        help='Eğitim batchlerinde Mixup/CutMix uygulama olasılığı (0 = kapalı).')
    parser.add_argument('--grad-clip', type=float, default=1.0,
                        help='Gradyan norm kırpma üst sınırı (0 = kapalı).')
    parser.add_argument('--momentum', type=float, default=0.9, help='SGD ve MuSGD için.')
    parser.add_argument('--transfer-learning', action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument('--augmentation', action=argparse.BooleanOptionalAction, default=True,
                        help='Eğitimde AlbumentationsX dönüşümleri (varsayılan açık).')
    parser.add_argument('--amp', action=argparse.BooleanOptionalAction, default=True, help='CUDA ve MPS karma hassasiyet (FP16).')
    parser.add_argument('--best-by', choices=['val_macro_f1', 'val_accuracy', 'val_loss'], default='val_macro_f1')
    parser.add_argument('--patience', type=nonnegative_int, default=15,
                        help='Early stopping: --best-by metriği bu kadar epoch iyileşmezse dur (0 = kapalı).')
    parser.add_argument('--class-weights', choices=['none', 'sqrt', 'balanced'], default='none',
                        help='Sınıf dengesizliği için eğitim kaybında sınıf ağırlığı.')
    parser.add_argument('--seed', type=nonnegative_int, default=42)
    parser.add_argument('--num-workers', type=nonnegative_int, default=0, help='Veri yükleme süreçleri (varsayılan 0).')
    parser.add_argument('--device', default='auto', help='auto, cpu, cuda, cuda:0 veya mps')


def classifier_param_ids(model):
    classifier = model.get_classifier() if hasattr(model, 'get_classifier') else None
    return {id(p) for p in classifier.parameters()} if isinstance(classifier, torch.nn.Module) else set()


def split_param_groups(model, lr, backbone_lr):
    head_ids = classifier_param_ids(model)
    head_params, backbone_params = [], []
    for p in model.parameters():
        if not p.requires_grad:
            continue
        (head_params if id(p) in head_ids else backbone_params).append(p)
    groups = []
    if backbone_params:
        groups.append({'params': backbone_params, 'lr': backbone_lr})
    if head_params:
        groups.append({'params': head_params, 'lr': lr})
    return groups


def make_optimizer(model, args, lr):
    backbone_lr = lr * args.backbone_lr_mult if args.transfer_learning else lr
    param_groups = split_param_groups(model, lr, backbone_lr)
    options = dict(weight_decay=args.weight_decay)
    if args.optimizer == 'adamw':
        return torch.optim.AdamW(param_groups, **options)
    if args.optimizer == 'adam':
        return torch.optim.Adam(param_groups, **options)
    momentum = dict(momentum=args.momentum, nesterov=args.momentum > 0)
    if args.optimizer == 'sgd':
        return torch.optim.SGD(param_groups, **options, **momentum)
    try:
        from ultralytics.optim.muon import MuSGD
    except ImportError as error:
        raise RuntimeError('MuSGD için pip install -r requirements-musgd.txt çalıştırın.') from error
    muon_groups = []
    for group in param_groups:
        muon_groups.append({'params': [p for p in group['params'] if p.ndim in (2, 4)], 'lr': group['lr'], 'use_muon': True})
        muon_groups.append({'params': [p for p in group['params'] if p.ndim not in (2, 4)], 'lr': group['lr'], 'use_muon': False})
    return MuSGD([g for g in muon_groups if g['params']], **options, **momentum)


def format_duration(seconds):
    mins, secs = divmod(int(seconds), 60)
    return f'{mins:02d}:{secs:02d}'


def print_progress_bar(prefix, step, total, elapsed, suffix=''):
    width = 24
    ratio = step / max(1, total)
    filled = int(width * ratio)
    bar = '█' * filled + ' ' * (width - filled)
    eta = (elapsed / step) * (total - step) if step > 0 else 0.0
    line = (
        f'\r{prefix}: {int(ratio * 100):3d}%|{bar}| '
        f'{step}/{total} [{format_duration(elapsed)}<{format_duration(eta)}] {suffix}'
    )
    sys.stdout.write(line)
    sys.stdout.flush()


def print_yolo_report(classes, actual, predicted, val_stats, train_stats, epoch_seconds, lr):
    prec, rec, f1, sup = precision_recall_fscore_support(
        actual, predicted, labels=range(len(classes)), zero_division=0
    )
    header = f'{"Class":>14} {"Images":>8} {"Acc":>9} {"P":>9} {"R":>9} {"F1":>9}'
    print(header, flush=True)
    print(
        f'{"all":>14} {len(actual):>8} {val_stats["accuracy"]:>9.4f} '
        f'{float(np.mean(prec)):>9.4f} {float(np.mean(rec)):>9.4f} {val_stats["macro_f1"]:>9.4f}',
        flush=True,
    )
    for idx, cls_name in enumerate(classes):
        cls_mask = actual == idx
        cls_acc = float(np.mean(predicted[cls_mask] == idx)) if np.any(cls_mask) else 0.0
        print(
            f'{cls_name:>14} {int(sup[idx]):>8} {cls_acc:>9.4f} '
            f'{prec[idx]:>9.4f} {rec[idx]:>9.4f} {f1[idx]:>9.4f}',
            flush=True,
        )
    ms_per_img = (epoch_seconds * 1000.0) / max(1, val_stats['total_samples'])
    print(
        f'Speed: {epoch_seconds:.2f}s/epoch ({ms_per_img:.1f}ms/img) | '
        f'Train Loss: {train_stats["loss"]:.4f} | Val Loss: {val_stats["loss"]:.4f} | LR: {lr:.6f}\n',
        flush=True,
    )


def mix_batch(images, labels, n_classes, *, mixup_alpha, cutmix_alpha, prob, label_smoothing):
    off = label_smoothing / n_classes
    on = 1.0 - label_smoothing + off
    targets = torch.full((labels.size(0), n_classes), off, device=labels.device, dtype=torch.float32)
    targets.scatter_(1, labels.unsqueeze(1), on)
    if prob <= 0 or labels.size(0) < 2 or (mixup_alpha <= 0 and cutmix_alpha <= 0) or random.random() >= prob:
        return images, targets

    use_cutmix = cutmix_alpha > 0 and (mixup_alpha <= 0 or random.random() < 0.5)
    alpha = cutmix_alpha if use_cutmix else mixup_alpha
    lam = float(np.random.beta(alpha, alpha))
    perm = torch.randperm(images.size(0), device=images.device)
    if use_cutmix:
        _, _, height, width = images.shape
        cut_ratio = math.sqrt(max(0.0, 1.0 - lam))
        cut_w = max(1, int(width * cut_ratio))
        cut_h = max(1, int(height * cut_ratio))
        cx = random.randint(0, width - 1)
        cy = random.randint(0, height - 1)
        x1 = max(0, cx - cut_w // 2)
        y1 = max(0, cy - cut_h // 2)
        x2 = min(width, cx + (cut_w + 1) // 2)
        y2 = min(height, cy + (cut_h + 1) // 2)
        mixed = images.clone()
        mixed[:, :, y1:y2, x1:x2] = images[perm, :, y1:y2, x1:x2]
        lam = 1.0 - ((x2 - x1) * (y2 - y1)) / (width * height)
        images = mixed
    else:
        images = lam * images + (1.0 - lam) * images[perm]
    targets = lam * targets + (1.0 - lam) * targets[perm]
    return images, targets


def soft_cross_entropy_sum(logits, targets, class_weights=None):
    loss_matrix = -(targets * torch.nn.functional.log_softmax(logits.float(), dim=1))
    if class_weights is not None:
        loss_matrix = loss_matrix * class_weights
    return loss_matrix.sum()


def run_epoch(
    model, loader, device, n_classes, amp, *,
    optimizer=None, scaler=None, accum_steps=1, class_weights=None, label_smoothing=0.0,
    mixup_alpha=0.0, cutmix_alpha=0.0, mixup_prob=0.0, grad_clip=0.0, progress_prefix='',
):
    training = optimizer is not None
    model.train(training)
    plain = torch.nn.CrossEntropyLoss(reduction='sum')
    true_batches, predicted_batches = [], []
    loss_sum = torch.zeros((), device=device)
    window_samples = 0
    total_steps = len(loader)
    t0 = time.perf_counter()

    if training:
        optimizer.zero_grad(set_to_none=True)

    with torch.set_grad_enabled(training):
        for step, (images, labels, _) in enumerate(loader, start=1):
            size = labels.numel()
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            if training:
                images, targets = mix_batch(
                    images, labels, n_classes,
                    mixup_alpha=mixup_alpha, cutmix_alpha=cutmix_alpha,
                    prob=mixup_prob, label_smoothing=label_smoothing,
                )
                true_batches.append(targets.argmax(dim=1).cpu())
            else:
                targets = None
                true_batches.append(labels.cpu())
            with torch.amp.autocast(device.type, dtype=torch.float16, enabled=amp):
                logits = model(images)
                loss = soft_cross_entropy_sum(logits, targets, class_weights) if training else plain(logits.float(), labels)
            if training:
                scaler.scale(loss).backward()
                window_samples += size
                if step % accum_steps == 0 or step == total_steps:
                    scaler.unscale_(optimizer)
                    for param in model.parameters():
                        if param.grad is not None:
                            param.grad.div_(window_samples)
                    if grad_clip > 0:
                        torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                    scaler.step(optimizer)
                    scaler.update()
                    optimizer.zero_grad(set_to_none=True)
                    window_samples = 0
                batch_plain_loss = soft_cross_entropy_sum(logits.detach(), targets)
            else:
                batch_plain_loss = loss.detach()
            loss_sum += batch_plain_loss
            predicted_batches.append(logits.detach().argmax(dim=1).cpu())

            if progress_prefix:
                seen = sum(b.numel() for b in true_batches)
                avg_loss = loss_sum.item() / max(1, seen)
                print_progress_bar(
                    progress_prefix, step, total_steps, time.perf_counter() - t0,
                    suffix=f'loss={avg_loss:.4f}',
                )

    if progress_prefix:
        sys.stdout.write('\n')
        sys.stdout.flush()

    actual = torch.cat(true_batches).numpy()
    predicted = torch.cat(predicted_batches).numpy()
    return {
        'loss': loss_sum.item() / len(actual),
        'accuracy': float(np.mean(actual == predicted)),
        'macro_f1': float(f1_score(actual, predicted, labels=range(n_classes), average='macro', zero_division=0)),
        'actual': actual,
        'predicted': predicted,
        'total_samples': len(actual),
        'elapsed': time.perf_counter() - t0,
    }


def train(args, name):
    lr = args.lr if args.lr is not None else LEARNING_RATES[args.optimizer][int(not args.transfer_learning)]
    if not math.isfinite(lr) or lr <= 0 or not math.isfinite(args.weight_decay) or args.weight_decay < 0:
        raise ValueError('LR pozitif, weight decay sıfır veya pozitif olmalı.')
    if not 0 <= args.momentum < 1:
        raise ValueError('Momentum [0, 1) aralığında olmalı.')
    if not 0 <= args.drop_rate < 1 or not 0 <= args.drop_path_rate < 1:
        raise ValueError('Dropout ve drop-path oranları [0, 1) aralığında olmalı.')
    if not 0 <= args.label_smoothing < 1:
        raise ValueError('Label smoothing [0, 1) aralığında olmalı.')
    if args.backbone_lr_mult <= 0:
        raise ValueError('Backbone LR çarpanı pozitif olmalı.')
    if not 0 <= args.mixup_prob <= 1 or args.mixup_alpha < 0 or args.cutmix_alpha < 0 or args.grad_clip < 0:
        raise ValueError('Mixup/CutMix ve gradyan kırpma parametreleri geçerli aralıkta olmalı.')

    seed_everything(args.seed)
    device = device_for(args.device)
    amp = args.amp and device.type in ('cuda', 'mps')
    use_scaler = amp and device.type == 'cuda'
    classes = read_classes(args.data / 'train')
    if len(classes) < 2:
        raise ValueError('Eğitim için en az iki sınıf gerekli.')

    resumed_checkpoint = None
    start_epoch = 1
    if args.resume is not None:
        if not args.resume.is_file():
            raise ValueError(f'Checkpoint bulunamadı: {args.resume}')
        resumed_checkpoint = torch.load(args.resume, map_location='cpu', weights_only=True)
        name = resumed_checkpoint['model']
        if resumed_checkpoint['classes'] != classes:
            raise ValueError('Checkpoint sınıfları veri seti sınıflarıyla eşleşmiyor.')
        start_epoch = int(resumed_checkpoint.get('best_epoch', 0)) + 1

    model = make_model(
        name, len(classes), args.transfer_learning if resumed_checkpoint is None else False,
        drop_rate=args.drop_rate, drop_path_rate=args.drop_path_rate,
    ).to(device)

    if resumed_checkpoint is not None:
        model.load_state_dict(resumed_checkpoint['state_dict'])

    preprocess = preprocessing_config(model, args.image_size)
    augmentation = AlbumentationsAugmentation(args.seed, image_size=args.image_size) if args.augmentation else None
    training = ScanDataset(args.data / 'train', classes, make_transform(preprocess, augmentation))
    validation = ScanDataset(args.data / 'validation', classes, make_transform(preprocess))
    training_loader = make_loader(training, args.batch_size, args.num_workers, device, shuffle=True, seed=args.seed)
    validation_loader = make_loader(validation, args.batch_size, args.num_workers, device)
    optimizer = make_optimizer(model, args, lr)
    head_ids = classifier_param_ids(model)
    backbone_params = [p for p in model.parameters() if p.requires_grad and id(p) not in head_ids]
    freeze_epochs = (
        min(args.freeze_backbone_epochs, max(0, args.epochs - 1))
        if (resumed_checkpoint is None and args.transfer_learning and head_ids)
        else 0
    )
    if freeze_epochs > 0:
        for param in backbone_params:
            param.requires_grad_(False)
    mixup_prob = args.mixup_prob if args.augmentation else 0.0

    class_weights = None
    if args.class_weights != 'none':
        counts = torch.bincount(torch.tensor([label for _, label in training.samples]), minlength=len(classes)).float()
        weights = (counts.sum() / (len(classes) * counts)) ** (0.5 if args.class_weights == 'sqrt' else 1.0)
        class_weights = (weights / weights.mean()).to(device)
        print('Sınıf ağırlıkları:', {c: round(float(w), 3) for c, w in zip(classes, class_weights.cpu())}, flush=True)

    total_epochs = args.epochs
    if start_epoch > total_epochs:
        raise ValueError(f'Checkpoint zaten {start_epoch - 1}. epochta; --epochs değeri bundan büyük olmalı.')

    remaining_epochs = total_epochs - start_epoch + 1
    warmup_epochs = 0 if resumed_checkpoint is not None else min(args.warmup_epochs, max(0, remaining_epochs - 1))
    if warmup_epochs > 0:
        warmup = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.1, total_iters=warmup_epochs)
        cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=max(1, remaining_epochs - warmup_epochs), eta_min=lr * 0.01,
        )
        scheduler = torch.optim.lr_scheduler.SequentialLR(
            optimizer, schedulers=[warmup, cosine], milestones=[warmup_epochs],
        )
    else:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, remaining_epochs), eta_min=lr * 0.01)

    scaler = torch.amp.GradScaler('cuda', enabled=use_scaler)

    run_dir = args.output / 'train' / f'{model_key(name)}_{timestamp()}'
    run_dir.mkdir(parents=True)
    settings = vars(args).copy()
    settings = {key: str(value) if isinstance(value, Path) else value for key, value in settings.items()}
    settings.update(lr=lr, device=str(device), amp=amp, torch_version=str(torch.__version__), timm_version=timm.__version__)
    if augmentation is not None:
        settings.update(augmentation_backend='AlbumentationsX', augmentation_version=augmentation.version)

    n_params = sum(p.numel() for p in model.parameters())
    settings.update(n_params=n_params)
    print(
        f'Training {name} | torch-{torch.__version__} {device.type.upper()} (AMP/FP16={amp}) | '
        f'{n_params:,} parameters | train={len(training)} val={len(validation)} | '
        f'epochs {start_epoch}..{total_epochs} -> {run_dir}',
        flush=True,
    )

    best_key, stale, started = None, 0, time.time()
    if resumed_checkpoint is not None and 'best_metrics' in resumed_checkpoint:
        prev = resumed_checkpoint['best_metrics']
        prev_primary = -prev['loss'] if args.best_by == 'val_loss' else prev[args.best_by.replace('val_', '')]
        best_key = (prev_primary, -prev['loss'])
        torch.save({
            'model': name, 'classes': classes, 'preprocess': preprocess,
            'settings': settings, 'best_epoch': start_epoch - 1, 'best_metrics': prev,
            'state_dict': model.state_dict(),
        }, run_dir / 'best.pt')

    with (run_dir / 'history.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.DictWriter(file, fieldnames=HISTORY_COLUMNS)
        writer.writeheader()
        for epoch in range(start_epoch, total_epochs + 1):
            if freeze_epochs > 0 and epoch == start_epoch + freeze_epochs:
                for param in backbone_params:
                    param.requires_grad_(True)
                print(f'Backbone katmanları çözüldü (epoch {epoch}).', flush=True)
            epoch_start = time.perf_counter()
            current_lr = optimizer.param_groups[-1]['lr']

            train_stats = run_epoch(
                model, training_loader, device, len(classes), amp,
                optimizer=optimizer, scaler=scaler, accum_steps=args.accum_steps,
                class_weights=class_weights, label_smoothing=args.label_smoothing,
                mixup_alpha=args.mixup_alpha, cutmix_alpha=args.cutmix_alpha,
                mixup_prob=mixup_prob, grad_clip=args.grad_clip,
                progress_prefix=f'Epoch {epoch}/{total_epochs} [train]',
            )
            val_stats = run_epoch(
                model, validation_loader, device, len(classes), amp,
                progress_prefix=f'Epoch {epoch}/{total_epochs} [val]  ',
            )
            epoch_seconds = time.perf_counter() - epoch_start

            print_yolo_report(
                classes, val_stats['actual'], val_stats['predicted'],
                val_stats, train_stats, epoch_seconds, current_lr,
            )

            row = {
                'epoch': epoch,
                'lr': current_lr,
                'train_loss': train_stats['loss'],
                'train_accuracy': train_stats['accuracy'],
                'train_macro_f1': train_stats['macro_f1'],
                'val_loss': val_stats['loss'],
                'val_accuracy': val_stats['accuracy'],
                'val_macro_f1': val_stats['macro_f1'],
                'epoch_seconds': round(epoch_seconds, 2),
            }
            if not all(math.isfinite(val) for val in row.values()):
                raise RuntimeError(f'Epoch {epoch}: sonlu olmayan kayıp veya metrik.')
            writer.writerow(row)
            file.flush()

            primary = -row['val_loss'] if args.best_by == 'val_loss' else row[args.best_by]
            key = (primary, -row['val_loss'])
            saved_metrics = {k: v for k, v in val_stats.items() if k in ('loss', 'accuracy', 'macro_f1')}
            if best_key is None or key > best_key:
                best_key, stale = key, 0
                temporary = run_dir / '.best.pt.tmp'
                try:
                    torch.save({
                        'model': name, 'classes': classes, 'preprocess': preprocess,
                        'settings': settings, 'best_epoch': epoch, 'best_metrics': saved_metrics,
                        'state_dict': model.state_dict(),
                    }, temporary)
                    temporary.replace(run_dir / 'best.pt')
                finally:
                    temporary.unlink(missing_ok=True)
            else:
                stale += 1

            scheduler.step()
            if device.type == 'mps':
                torch.mps.empty_cache()
            if args.patience and stale >= args.patience:
                print(f'Early stopping: {args.patience} epoch iyileşme yok (epoch {epoch}).', flush=True)
                break

    settings.update(train_seconds=round(time.time() - started, 1))
    checkpoint = torch.load(run_dir / 'best.pt', map_location='cpu', weights_only=True)
    checkpoint['settings'] = settings
    torch.save(checkpoint, run_dir / 'best.pt')
    try:
        from plots import plot_history
        plot_history(run_dir / 'history.csv', run_dir / 'curves.png', title=name)
    except Exception as error:
        print(f'Uyarı: eğitim grafiği çizilemedi: {error}', flush=True)
    print(f'Best checkpoint: {run_dir / "best.pt"}', flush=True)
    return run_dir


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Tek bir timm sınıflandırıcı eğit.')
    add_train_args(parser)
    parser.add_argument('--model', default='resnet18')
    parser.add_argument('--list-models', action='store_true')
    args = parser.parse_args()
    if args.list_models:
        print('\n'.join(MODEL_NAMES))
    else:
        try:
            train(args, args.model)
        except (OSError, ValueError, RuntimeError) as error:
            parser.exit(1, f'Hata: {error}\n')