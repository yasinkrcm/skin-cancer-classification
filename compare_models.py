"""Eğitilmiş modelleri karşılaştırır: eğri grafikleri, test metrikleri, confusion matrix, ROC, verimlilik.

Model seçimi VALIDATION macro-F1'e göre yapılır, rapor edilen sonuçlar TEST kümesindendir.
Kullanım: python compare_models.py --device auto
"""
import argparse
import time
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import auc, confusion_matrix, roc_curve

from pipeline import device_for, load_model, model_key
from plots import plot_history
from validate import add_validation_args, validate


def latest_runs(train_dir, models):
    groups = {}
    for path in sorted(train_dir.glob('*/best.pt')):
        groups.setdefault(path.parent.name.rsplit('_', 2)[0], []).append(path)
    names = [model_key(m) for m in models] if models else list(groups)
    missing = [n for n in names if n not in groups]
    if missing:
        raise ValueError(f'Checkpoint bulunamadı: {", ".join(missing)}')
    return {n: groups[n][-1] for n in names}


def latency_ms(path, device, runs=15):
    model, checkpoint = load_model(path, device)
    size = checkpoint['preprocess']['image_size']
    x = torch.randn(1, 3, size, size, device=device)
    with torch.inference_mode():
        for _ in range(3):
            model(x)
        if device.type == 'cuda':
            torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(runs):
            model(x)
        if device.type == 'cuda':
            torch.cuda.synchronize()
    return (time.perf_counter() - start) / runs * 1000


def main():
    parser = argparse.ArgumentParser(description='Modelleri karşılaştır ve rapor üret.')
    add_validation_args(parser)
    parser.add_argument('--models', nargs='+', help='Boşsa output/train altındaki tüm modeller (en yeni koşu).')
    parser.add_argument('--malignant-classes', nargs='+', default=['MEL', 'BCC', 'SCC', 'ACK', 'mel', 'bcc', 'akiec'],
                        help='Klinik olarak kritik sınıflar: bunların duyarlılığı ayrıca raporlanır.')
    args = parser.parse_args()
    args.split = 'test'
    device = device_for(args.device)
    runs = latest_runs(args.output / 'train', args.models)
    out = args.output / 'comparison'
    out.mkdir(parents=True, exist_ok=True)

    results, preds, histories = {}, {}, {}
    for name, ckpt in runs.items():
        checkpoint = torch.load(ckpt, map_location='cpu', weights_only=True)
        summary = validate(args, ckpt)
        report = Path(summary['report_dir'])
        per_class = pd.read_csv(report / 'per_class_metrics.csv').set_index('class')
        cfg = checkpoint['settings']
        row = dict(
            model=name, params_M=cfg.get('n_params', 0) / 1e6, best_epoch=checkpoint['best_epoch'],
            epochs_run=len(pd.read_csv(ckpt.parent / 'history.csv')), train_min=cfg.get('train_seconds', 0) / 60,
            val_macro_f1=checkpoint['best_metrics']['macro_f1'],
            test_accuracy=summary['accuracy'], test_balanced_acc=summary['balanced_accuracy'],
            test_macro_precision=summary['macro_precision'], test_macro_recall=summary['balanced_accuracy'],
            test_macro_f1=summary['macro_f1'], test_macro_auc=summary['macro_roc_auc_ovr'],
            latency_ms=latency_ms(ckpt, device),
        )
        for c in args.malignant_classes:
            if c in per_class.index:  # büyük/küçük harf farklı kodlar elenir
                row[f'recall_{c}'] = per_class.loc[c, 'recall_sensitivity']
        results[name] = row
        preds[name] = pd.read_csv(report / 'predictions.csv')
        histories[name] = ckpt.parent / 'history.csv'
        plot_history(histories[name], out / f'curves_{name}.png', title=name)

    table = pd.DataFrame(results.values()).sort_values('val_macro_f1', ascending=False)
    table.to_csv(out / 'comparison.csv', index=False)
    winner = table.iloc[0]['model']
    names, classes = list(results), [c[5:] for c in preds[next(iter(preds))].columns if c.startswith('prob_')]
    colors = dict(zip(names, plt.cm.tab10.colors))

    # 1) Validation eğrileri üst üste
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2), layout='constrained')
    for name in names:
        h = pd.read_csv(histories[name])
        for ax, key in zip(axes, ['loss', 'accuracy', 'macro_f1']):
            ax.plot(h['epoch'], h[f'val_{key}'], label=f'{name} (val)', color=colors[name])
            ax.plot(h['epoch'], h[f'train_{key}'], ls='--', alpha=0.5, color=colors[name])
            ax.set(title=key, xlabel='Epoch'); ax.grid(alpha=.3)
    axes[0].legend(); fig.suptitle('Validation (düz) ve train (kesikli) eğrileri')
    fig.savefig(out / 'curves_all.png', dpi=170); plt.close(fig)

    # 2) Test metrik çubukları
    cols = ['test_accuracy', 'test_balanced_acc', 'test_macro_f1', 'test_macro_auc'] + [c for c in table if c.startswith('recall_')]
    fig, ax = plt.subplots(figsize=(1.8 * len(cols) + 3, 4.5), layout='constrained')
    width = 0.8 / len(names)
    for i, name in enumerate(names):
        vals = [results[name].get(c, np.nan) for c in cols]
        bars = ax.bar(np.arange(len(cols)) + i * width, vals, width, label=name, color=colors[name])
        ax.bar_label(bars, fmt='%.2f', fontsize=7)
    ax.set_xticks(np.arange(len(cols)) + width * (len(names) - 1) / 2, [c.replace('test_', '') for c in cols], rotation=20)
    ax.set(ylim=(0, 1.08), title='Test kümesi karşılaştırması'); ax.legend(); ax.grid(axis='y', alpha=.3)
    fig.savefig(out / 'test_metrics.png', dpi=170); plt.close(fig)

    # 3) Normalize confusion matrisleri
    fig, axes = plt.subplots(1, len(names), figsize=(5.2 * len(names), 4.8), layout='constrained', squeeze=False)
    for ax, name in zip(axes[0], names):
        d = preds[name]
        m = confusion_matrix(d['true_label'], d['predicted_label'], labels=classes)
        norm = m / m.sum(axis=1, keepdims=True).clip(1)
        ax.imshow(norm, cmap='Blues', vmin=0, vmax=1)
        ax.set(xticks=range(len(classes)), xticklabels=classes, yticks=range(len(classes)), yticklabels=classes,
               title=name, xlabel='Tahmin', ylabel='Gerçek')
        for (i, j), v in np.ndenumerate(norm):
            ax.text(j, i, f'{v:.2f}\n({m[i, j]})', ha='center', va='center', fontsize=7, color='white' if v > .5 else 'black')
    fig.savefig(out / 'confusion_matrices.png', dpi=170); plt.close(fig)

    # 4) ROC (sınıf başına, model başına panel)
    fig, axes = plt.subplots(1, len(names), figsize=(5.2 * len(names), 4.6), layout='constrained', squeeze=False)
    for ax, name in zip(axes[0], names):
        d = preds[name]
        for c in classes:
            fpr, tpr, _ = roc_curve(d['true_label'] == c, d[f'prob_{c}'])
            ax.plot(fpr, tpr, label=f'{c} ({auc(fpr, tpr):.2f})')
        ax.plot([0, 1], [0, 1], 'k:', lw=1); ax.set(title=f'{name} ROC (OvR)', xlabel='FPR', ylabel='TPR'); ax.legend(fontsize=7)
    fig.savefig(out / 'roc_curves.png', dpi=170); plt.close(fig)

    # 5) Verimlilik
    fig, ax = plt.subplots(figsize=(6, 4.5), layout='constrained')
    for name in names:
        r = results[name]
        ax.scatter(r['params_M'], r['test_macro_f1'], s=60 + r['latency_ms'] * 4, color=colors[name], label=f"{name} ({r['latency_ms']:.0f} ms)")
        ax.annotate(name, (r['params_M'], r['test_macro_f1']), xytext=(5, 5), textcoords='offset points')
    ax.set(xlabel='Parametre (M)', ylabel='Test macro-F1', title='Doğruluk – boyut (nokta büyüklüğü = gecikme)'); ax.legend(fontsize=8)
    fig.savefig(out / 'efficiency.png', dpi=170); plt.close(fig)

    # Rapor
    md = ['# Model karşılaştırma raporu', '',
          f'Model seçimi validation macro-F1\'e göre yapılmıştır. **Seçilen model: `{winner}`**. Metrikler test kümesindendir.', '',
          table.round(4).to_markdown(index=False), '',
          '## Grafikler', '', '![curves](curves_all.png)', '', '![test](test_metrics.png)', '',
          '![cm](confusion_matrices.png)', '', '![roc](roc_curves.png)', '', '![eff](efficiency.png)', '']
    (out / 'comparison_report.md').write_text('\n'.join(md), encoding='utf-8')
    print(table.round(4).to_string(index=False))
    print(f'\nSeçilen model (val macro-F1): {winner}\nRapor: {out / "comparison_report.md"}\nAğırlık: {runs[winner]}')


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        raise SystemExit(f'Hata: {error}')