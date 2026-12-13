"""Sunum için gerçek veri seti, model metrikleri ve Grad-CAM grafiklerini üretir."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import (
    auc, average_precision_score, confusion_matrix, precision_recall_curve,
    precision_recall_fscore_support, roc_auc_score, roc_curve,
)

from class_info import info
from grad_cam import explain
from image_files import open_rgb
from pipeline import ScanDataset, load_model, make_loader, make_transform, model_key

NAVY = '#111827'
TEAL = '#4f46e5'
ORANGE = '#f59e0b'
RED = '#e11d48'
BLUE = '#3b82f6'
GREEN = '#059669'
PURPLE = '#7c3aed'
SLATE = '#475569'
CLASS_COLORS = {
    'ACK': '#3b82f6',
    'BCC': '#e11d48',
    'NEV': '#059669',
    'SCC': '#f59e0b',
    'SEK': '#7c3aed',
}
VARIANT_SPECS = [
    {
        'key': 'densenet121',
        'label': 'DenseNet-121',
        'scale': 'Küçük (Small)',
        'blocks': '[6, 12, 24, 16]',
        'last_ch': '1.024',
        'params_m': 6.96,
    },
    {
        'key': 'densenet169',
        'label': 'DenseNet-169',
        'scale': 'Orta (Medium)',
        'blocks': '[6, 12, 32, 32]',
        'last_ch': '1.664',
        'params_m': 12.49,
    },
    {
        'key': 'densenet201',
        'label': 'DenseNet-201',
        'scale': 'Büyük (Large)',
        'blocks': '[6, 12, 48, 32]',
        'last_ch': '1.920',
        'params_m': 18.10,
    },
]


def _style_axes():
    plt.rcParams.update({
        'font.family': 'sans-serif',
        'font.sans-serif': ['Arial', 'DejaVu Sans'],
        'axes.edgecolor': '#cbd5e1',
        'axes.linewidth': 0.8,
    })


def find_model_runs(output_dir: Path, model_names):
    train_dir = output_dir / 'train'
    runs = {}
    for name in model_names:
        prefix = f'{model_key(name)}_'
        candidates = sorted(
            d for d in train_dir.iterdir()
            if d.is_dir() and d.name.startswith(prefix) and (d / 'best.pt').is_file()
        ) if train_dir.is_dir() else []
        if not candidates:
            runs[name] = None
            continue
        run_dir = candidates[-1]
        ckpt = torch.load(run_dir / 'best.pt', map_location='cpu', weights_only=True)
        hist = pd.read_csv(run_dir / 'history.csv') if (run_dir / 'history.csv').is_file() else pd.DataFrame()
        settings = ckpt.get('settings', {})
        finished = settings.get('train_seconds') is not None
        runs[name] = {
            'name': name,
            'run_dir': run_dir,
            'ckpt_path': run_dir / 'best.pt',
            'checkpoint': ckpt,
            'history': hist,
            'finished': finished,
            'epochs_run': len(hist),
            'best_epoch': int(ckpt.get('best_epoch', 0)),
            'train_seconds': settings.get('train_seconds'),
            'settings': settings,
        }
    return runs


def _existing_test_predictions(output_dir: Path, run_dir_name: str, split: str):
    val_dir = output_dir / 'validation'
    if not val_dir.is_dir():
        return None
    matches = sorted(
        d for d in val_dir.iterdir()
        if d.is_dir() and d.name.startswith(f'{run_dir_name}_{split}_') and (d / 'predictions.csv').is_file()
    )
    return matches[-1] / 'predictions.csv' if matches else None


def get_predictions(run_info, data_dir: Path, output_dir: Path, cache_dir: Path, split: str, device: torch.device):
    cache_dir.mkdir(parents=True, exist_ok=True)
    run_name = run_info['run_dir'].name
    existing = _existing_test_predictions(output_dir, run_name, split)
    if existing is not None:
        return pd.read_csv(existing)

    cache_file = cache_dir / f'{run_name}_{split}_ep{run_info["best_epoch"]}_predictions.csv'
    if cache_file.is_file():
        return pd.read_csv(cache_file)

    model, ckpt = load_model(run_info['ckpt_path'], device)
    classes = ckpt['classes']
    ds = ScanDataset(data_dir / split, classes, make_transform(ckpt['preprocess']))
    loader = make_loader(ds, batch_size=32, workers=0, device=device)
    rows = []
    with torch.inference_mode():
        for images, labels, paths in loader:
            probs = model(images.to(device)).float().softmax(dim=1).cpu().numpy()
            for rel_path, label_idx, prob_vec in zip(paths, labels.numpy(), probs):
                pred_idx = int(np.argmax(prob_vec))
                row = {
                    'image': rel_path,
                    'true_label': classes[int(label_idx)],
                    'predicted_label': classes[pred_idx],
                    'confidence': float(prob_vec[pred_idx]),
                }
                for c, p in zip(classes, prob_vec):
                    row[f'prob_{c}'] = float(p)
                rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(cache_file, index=False)
    return df


def compute_split_metrics(pred_df: pd.DataFrame, manifest_df: pd.DataFrame, split: str, classes):
    prob_cols = [f'prob_{c}' for c in classes]
    y_true_str = pred_df['true_label'].values
    c2i = {c: i for i, c in enumerate(classes)}
    y_true = np.array([c2i[s] for s in y_true_str])
    probs = pred_df[prob_cols].values
    y_pred = probs.argmax(axis=1)

    prec, rec, f1, sup = precision_recall_fscore_support(y_true, y_pred, labels=range(len(classes)), zero_division=0)
    cm_img = confusion_matrix(y_true, y_pred, labels=range(len(classes)))
    per_class = {}
    for i, c in enumerate(classes):
        is_c = (y_true == i).astype(int)
        per_class[c] = {
            'support': int(sup[i]),
            'precision': float(prec[i]),
            'recall': float(rec[i]),
            'f1': float(f1[i]),
            'roc_auc': float(roc_auc_score(is_c, probs[:, i])),
            'ap': float(average_precision_score(is_c, probs[:, i])),
        }

    # Patient-level metrics (average softmax probabilities per unique patient group)
    sm_split = manifest_df[manifest_df['split'] == split].copy()
    sm_split['basename'] = sm_split['relative_path'].map(lambda p: Path(p).name)
    tmp = pred_df.copy()
    tmp['basename'] = tmp['image'].map(lambda p: Path(p).name)
    merged = tmp.merge(sm_split[['basename', 'class', 'group']], left_on=['basename', 'true_label'], right_on=['basename', 'class'], how='left')
    pat_df = merged.groupby('group').agg({**{col: 'mean' for col in prob_cols}, 'true_label': 'first'}).reset_index()
    pat_probs = pat_df[prob_cols].values
    pat_true = np.array([c2i[s] for s in pat_df['true_label'].values])
    pat_pred = pat_probs.argmax(axis=1)
    cm_pat = confusion_matrix(pat_true, pat_pred, labels=range(len(classes)))

    return {
        'n_images': len(y_true),
        'n_patients': len(pat_true),
        'accuracy': float(np.mean(y_pred == y_true)),
        'balanced_accuracy': float(rec.mean()),
        'macro_precision': float(prec.mean()),
        'macro_recall': float(rec.mean()),
        'macro_f1': float(f1.mean()),
        'macro_roc_auc': float(np.mean([per_class[c]['roc_auc'] for c in classes])),
        'macro_ap': float(np.mean([per_class[c]['ap'] for c in classes])),
        'patient_accuracy': float(np.mean(pat_pred == pat_true)),
        'patient_correct': int((pat_pred == pat_true).sum()),
        'cm_image': cm_img,
        'cm_patient': cm_pat,
        'per_class': per_class,
        'y_true': y_true,
        'probs': probs,
    }


def make_ensemble_df(pred_dfs):
    base = pred_dfs[0].copy()
    prob_cols = [c for c in base.columns if c.startswith('prob_')]
    classes = [c[5:] for c in prob_cols]
    avg_probs = np.mean([df[prob_cols].values for df in pred_dfs], axis=0)
    for idx, col in enumerate(prob_cols):
        base[col] = avg_probs[:, idx]
    pred_idx = avg_probs.argmax(axis=1)
    base['predicted_label'] = [classes[i] for i in pred_idx]
    base['confidence'] = avg_probs.max(axis=1)
    return base


def plot_samples_grid(data_dir: Path, manifest_df: pd.DataFrame, out_path: Path):
    _style_axes()
    classes = ['ACK', 'BCC', 'NEV', 'SCC', 'SEK']
    risk_badge = {
        'ACK': ('Kanser Öncesi', '#0f52ba'),
        'BCC': ('Kötü Huylu', '#b91c1c'),
        'NEV': ('İyi Huylu', '#0f766e'),
        'SCC': ('Kötü Huylu', '#b91c1c'),
        'SEK': ('İyi Huylu', '#0f766e'),
    }
    rng = np.random.default_rng(42)
    fig, axes = plt.subplots(2, 5, figsize=(13.5, 5.8), layout='constrained')
    fig.suptitle('PAD-UFES-20 (skin-cancer) Veri Seti — 5 Cilt Lezyonu Sınıfından Örnek Görüntüler',
                 fontsize=13, fontweight='bold', color=NAVY)
    for col, cls in enumerate(classes):
        pool = sorted((data_dir / 'test' / cls).glob('*'))
        if len(pool) < 2:
            pool = sorted((data_dir / 'train' / cls).glob('*'))
        picks = [pool[i] for i in sorted(rng.choice(len(pool), size=min(2, len(pool)), replace=False))]
        for row, img_path in enumerate(picks):
            ax = axes[row, col]
            img = open_rgb(img_path)
            w, h = img.size
            ax.imshow(img)
            ax.set_xticks([])
            ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_edgecolor('#cbd5e1')
                sp.set_linewidth(0.8)
            pat_id = '_'.join(img_path.stem.split('_')[:2])
            ax.set_xlabel(f'Hasta: {pat_id} • {w}×{h}', fontsize=8, color='#334155', labelpad=4)
            if row == 0:
                badge_txt, badge_clr = risk_badge[cls]
                tr_name = info(cls)['tr'].split('(')[0].strip()
                ax.set_title(f'{cls}\n{tr_name} ({badge_txt})', fontsize=9.5, fontweight='bold', color=badge_clr, pad=6)
    fig.savefig(out_path, dpi=200, facecolor='white')
    plt.close(fig)


def plot_split_distribution(manifest_df: pd.DataFrame, out_path: Path):
    _style_axes()
    classes = ['ACK', 'BCC', 'NEV', 'SCC', 'SEK']
    inc = manifest_df[manifest_df['split'].isin(['train', 'validation', 'test'])].copy()
    splits = ['train', 'validation', 'test']
    split_labels = {
        'train': f'Train (%70 • {int((inc["split"] == "train").sum()):,} / {inc[inc["split"] == "train"]["group"].nunique():,} H.)'.replace(',', '.'),
        'validation': f'Val (%15 • {int((inc["split"] == "validation").sum()):,} / {inc[inc["split"] == "validation"]["group"].nunique():,} H.)'.replace(',', '.'),
        'test': f'Test (%15 • {int((inc["split"] == "test").sum()):,} / {inc[inc["split"] == "test"]["group"].nunique():,} H.)'.replace(',', '.'),
    }
    colors = {'train': NAVY, 'validation': TEAL, 'test': ORANGE}

    img_counts = inc.groupby(['class', 'split']).size().unstack(fill_value=0).reindex(classes)
    pat_counts = inc.groupby(['class', 'split'])['group'].nunique().unstack(fill_value=0).reindex(classes)

    fig, axes = plt.subplots(1, 2, figsize=(13.2, 4.3), layout='constrained')
    x = np.arange(len(classes))
    w = 0.25

    for idx, (ax, df_cnt, title, ylabel) in enumerate([
        (axes[0], img_counts, 'Sınıf Bazında Görüntü Dağılımı (Toplam: 2.217)', 'Görüntü Sayısı'),
        (axes[1], pat_counts, 'Sınıf Bazında Benzersiz Hasta Dağılımı (1.036 + 118 + 192 = 1.346)', 'Benzersiz Hasta Sayısı'),
    ]):
        for j, sp in enumerate(splits):
            vals = df_cnt[sp].values
            bars = ax.bar(x + (j - 1) * w, vals, w, label=split_labels[sp], color=colors[sp])
            ax.bar_label(bars, fontsize=8.5, fontweight='bold', color='#1e293b', padding=2)
        ax.set_xticks(x, classes, fontweight='bold', fontsize=9.5)
        ax.set_ylabel(ylabel, fontweight='bold', fontsize=9.5, color='#1e293b')
        ax.set_title(title, fontweight='bold', fontsize=10.5, color=NAVY, pad=8)
        ax.set_ylim(0, df_cnt.values.max() * 1.18)
        ax.grid(axis='y', alpha=0.25)
        ax.legend(fontsize=8, framealpha=0.95)
    fig.savefig(out_path, dpi=200, facecolor='white')
    plt.close(fig)


def plot_densenet_scaling(eval_results: dict, out_path: Path):
    _style_axes()
    fig = plt.figure(figsize=(10.5, 4.8), layout='constrained')
    gs = fig.add_gridspec(1, 2, width_ratios=[1.15, 1.0])

    # Left: Schematic scaling flow + DenseNet formula
    ax_l = fig.add_subplot(gs[0, 0])
    ax_l.set_xlim(0, 10)
    ax_l.set_ylim(0, 10)
    ax_l.axis('off')
    ax_l.set_title('DenseNet Yoğun Bağlantı Ölçekleme (Huang et al., 2017)', fontsize=9.8, fontweight='bold', color=NAVY)

    boxes = [
        (0.3, 5.2, 2.8, 3.3, '#e8f1f8', '#2b6cb0', 'Temel Ağ (121)\nÇözünürlük: 224×224\nBlok: [6,12,24,16]\n6,96M Parametre'),
        (3.6, 5.0, 2.8, 3.7, '#e6f4f1', TEAL, 'Orta Ölçek (169)\nÇözünürlük: 224×224\nBlok: [6,12,32,32]\n12,49M Parametre'),
        (6.9, 4.7, 2.8, 4.3, '#fef3e7', '#d97706', 'Büyük Ölçek (201)\nÇözünürlük: 224×224\nBlok: [6,12,48,32]\n18,10M Parametre'),
    ]
    for x0, y0, bw, bh, bg, edge, txt in boxes:
        rect = patches.FancyBboxPatch((x0, y0), bw, bh, boxstyle='round,pad=0.15,rounding_size=0.2',
                                      facecolor=bg, edgecolor=edge, linewidth=1.4)
        ax_l.add_patch(rect)
        ax_l.text(x0 + bw / 2, y0 + bh / 2, txt, ha='center', va='center', fontsize=7.8, fontweight='bold', color=NAVY)

    ax_l.annotate('', xy=(3.55, 6.85), xytext=(3.15, 6.85), arrowprops=dict(arrowstyle='->', color=NAVY, lw=1.4))
    ax_l.annotate('', xy=(6.85, 6.85), xytext=(6.45, 6.85), arrowprops=dict(arrowstyle='->', color=NAVY, lw=1.4))

    formula_box = patches.FancyBboxPatch((0.3, 0.7), 9.4, 3.0, boxstyle='round,pad=0.18,rounding_size=0.2',
                                         facecolor='#f8fafc', edgecolor='#475569', linewidth=1.2)
    ax_l.add_patch(formula_box)
    ax_l.text(
        5.0, 2.2,
        'Yoğun Bağlantı (Dense Connectivity) Formülü:\n'
        'x_l = H_l([x_0, x_1, ..., x_{l-1}])   |   Büyüme Oranı: k = 32   |   Sıkıştırma: θ = 0.5\n'
        'Her katman önceki tüm özellik haritalarını yeniden kullanarak gradyan akışını korur!',
        ha='center', va='center', fontsize=7.9, color=NAVY, fontweight='bold',
    )

    # Right: Parameter size vs test performance
    ax_r = fig.add_subplot(gs[0, 1])
    ax_r.set_title('Parametre Boyutu vs Cilt Lezyonu Test Başarımı', fontsize=9.8, fontweight='bold', color=NAVY)
    pts = []
    for spec in VARIANT_SPECS:
        res = eval_results.get(spec['key'])
        if res and res['finished']:
            pts.append((
                spec['params_m'],
                spec['label'].replace('DenseNet-', 'DN'),
                res['test']['accuracy'] * 100,
                res['test']['patient_accuracy'] * 100,
                res['test']['macro_roc_auc'] * 100,
            ))

    if pts:
        xs = [p[0] for p in pts]
        accs = [p[2] for p in pts]
        pat_accs = [p[3] for p in pts]
        aucs = [p[4] for p in pts]
        ax_r.plot(xs, accs, '-o', color=NAVY, lw=1.8, label='Görüntü Test Accuracy (%)')
        ax_r.plot(xs, pat_accs, '-s', color=TEAL, lw=1.8, label='Hasta Bazlı Accuracy (%)')
        ax_r.plot(xs, aucs, '-^', color=RED, lw=1.8, label='Macro ROC-AUC (%)')
        for x_v, lbl, acc_v, pat_v, auc_v in pts:
            box_txt = f'{lbl}\nGörüntü: %{acc_v:.2f}\nHasta: %{pat_v:.2f}\nAUC: %{auc_v:.2f}'
            ax_r.annotate(
                box_txt, (x_v, acc_v),
                xytext=(24 if len(pts) == 1 else 0, -44 if acc_v > 70 else 22), textcoords='offset points',
                ha='center', fontsize=7.3,
                bbox=dict(boxstyle='round,pad=0.32', fc='#f8fafc', ec=TEAL, lw=0.9),
                arrowprops=dict(arrowstyle='-', color=TEAL, lw=0.8),
            )
    else:
        ax_r.text(10, 82, 'Tamamlanan model bekleniyor', ha='center', color=SLATE)
    ax_r.set_xlim(4, 21)
    ax_r.set_ylim(60, 100)
    ax_r.set_xlabel('Parametre Sayısı (Milyon)', fontsize=8.8, fontweight='bold')
    ax_r.set_ylabel('Test Başarımı (%)', fontsize=8.8, fontweight='bold')
    ax_r.grid(alpha=0.28)
    ax_r.legend(loc='lower right', fontsize=7.5, framealpha=0.95)
    fig.savefig(out_path, dpi=200, facecolor='white')
    plt.close(fig)


def plot_densenet_arch(out_path: Path):
    _style_axes()
    fig, ax = plt.subplots(figsize=(13.2, 3.6), layout='constrained')
    ax.set_xlim(0, 15)
    ax.set_ylim(0, 6.2)
    ax.axis('off')
    ax.text(7.5, 5.85, 'DenseNet Temel Yapı Taşı: Dense Block (Darboğaz Katmanı) + Transition Küçültme Bloğu',
            ha='center', va='center', fontsize=11.5, fontweight='bold', color=NAVY)
    ax.text(7.5, 5.2, 'Yoğun Artık/Birleştirme Bağlantıları (Dense Skip Connections — Kanal Birleştirme [x_0, ..., x_l])',
            ha='center', va='center', fontsize=9, fontweight='bold', color=RED)

    nodes = [
        (0.4, 1.5, 2.2, 2.3, '#f1f5f9', '#475569', 'Cilt Lezyonu\nGirdi Tensörü\n(224×224×C)'),
        (3.2, 1.5, 2.3, 2.3, '#e8f1f8', '#2b6cb0', '1×1 Conv Darboğaz\nBN + ReLU\n(4×k = 128 Kanal)'),
        (6.1, 1.5, 2.3, 2.3, '#e6f4f1', TEAL, '3×3 Conv Üretici\nBN + ReLU\n(k = 32 Yeni Kanal)'),
        (9.0, 1.5, 2.3, 2.3, '#fef3e7', '#d97706', 'Kanal Birleştirme\nConcat([x_0..x_l])\n(Özellik Yeniden Kullanımı)'),
        (11.9, 1.5, 2.5, 2.3, '#f3e8ff', PURPLE, 'Transition Katmanı\n1×1 Conv (θ=0.5)\n+ 2×2 AvgPool'),
    ]
    for x0, y0, bw, bh, bg, edge, txt in nodes:
        rect = patches.FancyBboxPatch((x0, y0), bw, bh, boxstyle='round,pad=0.12,rounding_size=0.18',
                                      facecolor=bg, edgecolor=edge, linewidth=1.6)
        ax.add_patch(rect)
        ax.text(x0 + bw / 2, y0 + bh / 2, txt, ha='center', va='center', fontsize=8.3, fontweight='bold', color=NAVY)

    for x_start, x_end in [(2.7, 3.12), (5.6, 6.02), (8.5, 8.92), (11.4, 11.82)]:
        ax.annotate('', xy=(x_end, 2.65), xytext=(x_start, 2.65), arrowprops=dict(arrowstyle='->', color=NAVY, lw=1.6))

    # Curved skip connections into Concat
    for sx, rad in [(1.5, -0.28), (4.35, -0.22)]:
        arc = patches.FancyArrowPatch(
            (sx, 3.85), (10.15, 3.85),
            connectionstyle=f'arc3,rad={rad}', linestyle='--', color=RED, linewidth=1.4,
            arrowstyle='->', mutation_scale=12,
        )
        ax.add_patch(arc)

    ax.text(7.5, 0.55,
            'Avantaj: Erken katmanlardaki pigment sınırları ve renk geçişleri kaybolmadan son sınıflandırıcıya (GAP + Linear) aktarılır.',
            ha='center', va='center', fontsize=8.6, style='italic', color='#334155')
    fig.savefig(out_path, dpi=200, facecolor='white')
    plt.close(fig)


def plot_roc_pr_pair(model_label: str, val_res: dict | None, test_res: dict | None, classes, out_path: Path, pending_note: str = ''):
    _style_axes()
    if val_res is None or test_res is None:
        fig, ax = plt.subplots(figsize=(13.2, 3.8), layout='constrained')
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.axis('off')
        rect = patches.FancyBboxPatch((0.03, 0.1), 0.94, 0.8, boxstyle='round,pad=0.02,rounding_size=0.04',
                                      facecolor='#f8fafc', edgecolor='#cbd5e1', linewidth=1.5, linestyle='--')
        ax.add_patch(rect)
        ax.text(0.5, 0.56, f'{model_label} — ROC-AUC ve Precision-Recall Eğrileri Bekleniyor',
                ha='center', va='center', fontsize=13, fontweight='bold', color=NAVY)
        ax.text(0.5, 0.38, pending_note or 'Eğitim tamamlandığında generate_presentation.py ile otomatik doldurulacaktır.',
                ha='center', va='center', fontsize=10, color=SLATE)
        fig.savefig(out_path, dpi=200, facecolor='white')
        plt.close(fig)
        return

    fig, axes = plt.subplots(1, 4, figsize=(15.5, 4.9), layout='constrained')
    panels = [
        (axes[0], axes[1], val_res, 'Validasyon Kümesi'),
        (axes[2], axes[3], test_res, 'Test Kümesi'),
    ]
    for ax_roc, ax_pr, res, split_title in panels:
        y_true = res['y_true']
        probs = res['probs']
        for i, cls in enumerate(classes):
            is_c = (y_true == i).astype(int)
            fpr, tpr, _ = roc_curve(is_c, probs[:, i])
            roc_v = auc(fpr, tpr)
            ax_roc.plot(fpr, tpr, lw=1.6, color=CLASS_COLORS.get(cls), label=f'{cls} (AUC = {roc_v:.4f})')

            prec, rec, _ = precision_recall_curve(is_c, probs[:, i])
            ap_v = average_precision_score(is_c, probs[:, i])
            ax_pr.plot(rec, prec, lw=1.6, color=CLASS_COLORS.get(cls), label=f'{cls} (AP = {ap_v:.4f})')

        ax_roc.plot([0, 1], [0, 1], '--', color='gray', lw=0.9, label='Rastgele (0.50)')
        ax_roc.set(
            xlim=(0, 1.0), ylim=(0, 1.02),
            xlabel='False Positive Rate (1 - Özgüllük)', ylabel='True Positive Rate (Duyarlılık)',
            title=f'{model_label} — {split_title}\nSınıf Bazlı ROC Eğrileri (Macro AUC = {res["macro_roc_auc"]:.4f})',
        )
        ax_roc.title.set_fontsize(8.6)
        ax_roc.title.set_fontweight('bold')
        ax_roc.grid(alpha=0.25)
        ax_roc.legend(loc='lower right', fontsize=7.0, framealpha=0.9)

        ax_pr.set(
            xlim=(0, 1.0), ylim=(0, 1.02),
            xlabel='Recall (Duyarlılık)', ylabel='Precision (Kesinlik)',
            title=f'{model_label} — {split_title}\nPrecision-Recall Eğrileri (Macro AP = {res["macro_ap"]:.4f})',
        )
        ax_pr.title.set_fontsize(8.6)
        ax_pr.title.set_fontweight('bold')
        ax_pr.grid(alpha=0.25)
        ax_pr.legend(loc='lower left', fontsize=7.0, framealpha=0.9)

    fig.savefig(out_path, dpi=200, facecolor='white')
    plt.close(fig)


def plot_train_curves(history_df: pd.DataFrame, model_label: str, out_path: Path):
    _style_axes()
    fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.1), layout='constrained')
    ep = history_df['epoch'].values
    axes[0].plot(ep, history_df['train_loss'], color=BLUE, lw=1.5, label='Train')
    axes[0].plot(ep, history_df['val_loss'], color=ORANGE, lw=1.5, label='Val')
    axes[0].set(title=f'{model_label} Loss', xlabel='Epoch')
    axes[0].title.set_fontsize(9.5)
    axes[0].title.set_fontweight('bold')
    axes[0].grid(alpha=0.25)
    axes[0].legend(fontsize=8)

    axes[1].plot(ep, history_df['train_accuracy'], color=BLUE, lw=1.5, label='Train')
    axes[1].plot(ep, history_df['val_accuracy'], color=ORANGE, lw=1.5, label='Val')
    axes[1].set(title=f'{model_label} Accuracy', xlabel='Epoch', ylim=(0, 1.02))
    axes[1].title.set_fontsize(9.5)
    axes[1].title.set_fontweight('bold')
    axes[1].grid(alpha=0.25)
    axes[1].legend(fontsize=8)

    fig.savefig(out_path, dpi=200, facecolor='white')
    plt.close(fig)


def plot_all_train_curves(curves: list[tuple[str, pd.DataFrame, int]], out_path: Path):
    """Her model için tam genişlikte bir satır: Loss | Accuracy | Macro-F1 (3 satırlı kombine figür)."""
    _style_axes()
    fig, axes = plt.subplots(len(curves), 3, figsize=(12.6, 2.1 * len(curves)), layout='constrained')
    axes = np.atleast_2d(axes)
    panels = [
        ('train_loss', 'val_loss', 'Loss', None),
        ('train_accuracy', 'val_accuracy', 'Accuracy', (0, 1.02)),
        ('train_macro_f1', 'val_macro_f1', 'Macro-F1', (0, 1.02)),
    ]
    for row, (label, hist, best_ep) in enumerate(curves):
        ep = hist['epoch'].values
        for col, (tr_col, va_col, name, ylim) in enumerate(panels):
            ax = axes[row, col]
            ax.plot(ep, hist[tr_col], color=BLUE, lw=1.4, label='Train')
            ax.plot(ep, hist[va_col], color=ORANGE, lw=1.4, label='Val')
            if best_ep and best_ep in ep:
                ax.axvline(best_ep, color='#475569', ls=':', lw=1.3,
                           label=f'Best epoch {best_ep}')
            ax.set(title=f'{label} · {name}', xlabel='Epoch')
            if ylim:
                ax.set_ylim(*ylim)
            ax.grid(alpha=0.25)
            ax.legend(fontsize=7.5)
            ax.title.set_fontsize(10.5)
            ax.title.set_fontweight('bold')
    fig.savefig(out_path, dpi=200, facecolor='white')
    plt.close(fig)


def plot_test_comparison_bars(rows: list, out_path: Path):
    _style_axes()
    metrics = [
        ('accuracy', 'Görüntü Acc (%)', NAVY),
        ('macro_precision', 'Precision (%)', BLUE),
        ('macro_recall', 'Recall (%)', GREEN),
        ('macro_f1', 'Macro F1 (%)', ORANGE),
        ('macro_roc_auc', 'ROC-AUC (%)', RED),
        ('patient_accuracy', 'Hasta Acc (%)', TEAL),
    ]
    fig, ax = plt.subplots(figsize=(7.6, 3.8), layout='constrained')
    x = np.arange(len(rows))
    n_m = len(metrics)
    w = 0.82 / n_m
    for j, (key, lbl, clr) in enumerate(metrics):
        vals = [r[key] * 100 for r in rows]
        offset = (j - (n_m - 1) / 2) * w
        bars = ax.bar(x + offset, vals, w, label=lbl, color=clr)
        ax.bar_label(bars, fmt='%.1f', fontsize=6.6, fontweight='bold', padding=2)

    ax.set_xticks(x, [r['x_label'] for r in rows], fontsize=8.3, fontweight='bold')
    ax.set_ylim(0, 108)
    ax.set_ylabel('Başarım (%)', fontsize=8.8, fontweight='bold')
    ax.set_title('Test Performans Kıyaslaması (333 Görüntü / 192 Hasta • Y Ekseni: 0–100)',
                 fontsize=9.5, fontweight='bold', color=NAVY)
    ax.grid(axis='y', alpha=0.25)
    ax.legend(ncol=3, fontsize=7.2, loc='lower right', framealpha=0.95)
    fig.savefig(out_path, dpi=200, facecolor='white')
    plt.close(fig)


def plot_confusion_matrices(eval_results: dict, classes, out_path: Path):
    _style_axes()
    finished = [spec for spec in VARIANT_SPECS if eval_results.get(spec['key']) and eval_results[spec['key']]['finished']]
    n = max(1, len(finished))
    fig, axes = plt.subplots(2, n, figsize=(3.9 * n + 1.2, 6.2), layout='constrained', squeeze=False)
    fig.suptitle('Cilt Lezyonu Test Verisi Karmaşıklık Matrisleri — Tamamlanan Varyantlar',
                 fontsize=10.5, fontweight='bold', color=NAVY)

    if not finished:
        axes[0, 0].text(0.5, 0.5, 'Tamamlanan model yok', ha='center', va='center')
        fig.savefig(out_path, dpi=200, facecolor='white')
        plt.close(fig)
        return

    for col, spec in enumerate(finished):
        res = eval_results[spec['key']]['test']
        for row_idx, (cm_key, cmap, title_suffix, acc_val) in enumerate([
            ('cm_image', 'Blues', f'Görüntü CM (Acc: %{res["accuracy"]*100:.2f})', res['accuracy']),
            ('cm_patient', 'YlGn', f'Hasta Bazlı CM (Acc: %{res["patient_accuracy"]*100:.2f})', res['patient_accuracy']),
        ]):
            ax = axes[row_idx, col]
            cm = res[cm_key]
            norm = cm / cm.sum(axis=1, keepdims=True).clip(1)
            ax.imshow(norm, cmap=cmap, vmin=0, vmax=1)
            ax.set_xticks(range(len(classes)), classes, fontsize=7.5, fontweight='bold')
            ax.set_yticks(range(len(classes)), classes, fontsize=7.5, fontweight='bold')
            ax.set_title(f'{spec["label"]} — {title_suffix}', fontsize=8.0, fontweight='bold', color=NAVY)
            if row_idx == 1:
                ax.set_xlabel('Tahmin Edilen Sınıf', fontsize=8.0, fontweight='bold')
            if col == 0:
                unit_lbl = '333 Görüntü' if row_idx == 0 else '192 Hasta'
                ax.set_ylabel(f'Gerçek Sınıf ({unit_lbl})', fontsize=8.0, fontweight='bold')
            for (i, j), v in np.ndenumerate(norm):
                ax.text(j, i, f'{cm[i, j]}\n(%{v*100:.1f})', ha='center', va='center',
                        fontsize=6.5, color='white' if v > 0.52 else '#0f172a', fontweight='bold')

    fig.savefig(out_path, dpi=200, facecolor='white')
    plt.close(fig)


def plot_gradcam_grid(eval_results: dict, data_dir: Path, classes, device: torch.device, out_path: Path):
    _style_axes()
    finished = [spec for spec in VARIANT_SPECS if eval_results.get(spec['key']) and eval_results[spec['key']]['finished']]
    if not finished:
        fig, ax = plt.subplots(figsize=(8.8, 5.2), layout='constrained')
        ax.axis('off')
        ax.text(0.5, 0.5, 'Grad-CAM için tamamlanmış model bekleniyor.', ha='center', va='center', fontsize=12)
        fig.savefig(out_path, dpi=200, facecolor='white')
        plt.close(fig)
        return

    # Select 3 clinically meaningful test images from the first finished model's predictions
    first_preds = eval_results[finished[0]['key']]['test_df']
    picked = []
    # 1) High-confidence correct BCC (malign)
    bcc_ok = first_preds[(first_preds['true_label'] == 'BCC') & (first_preds['predicted_label'] == 'BCC')].sort_values('confidence', ascending=False)
    if len(bcc_ok):
        picked.append((bcc_ok.iloc[0]['image'], 'BCC'))
    # 2) High-confidence correct ACK (premalign)
    ack_ok = first_preds[(first_preds['true_label'] == 'ACK') & (first_preds['predicted_label'] == 'ACK')].sort_values('confidence', ascending=False)
    if len(ack_ok):
        picked.append((ack_ok.iloc[0]['image'], 'ACK'))
    # 3) High-confidence correct SCC or challenging case
    scc_ok = first_preds[(first_preds['true_label'] == 'SCC') & (first_preds['predicted_label'] == 'SCC')].sort_values('confidence', ascending=False)
    if len(scc_ok):
        picked.append((scc_ok.iloc[0]['image'], 'SCC'))
    else:
        nev_ok = first_preds[(first_preds['true_label'] == 'NEV') & (first_preds['predicted_label'] == 'NEV')].sort_values('confidence', ascending=False)
        if len(nev_ok):
            picked.append((nev_ok.iloc[0]['image'], 'NEV'))

    loaded_models = []
    for spec in finished:
        model, ckpt = load_model(eval_results[spec['key']]['run_info']['ckpt_path'], device)
        loaded_models.append((spec, model, ckpt['preprocess'], make_transform(ckpt['preprocess'])))

    n_cols = 1 + len(loaded_models)
    n_rows = len(picked)
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(2.6 * n_cols + 1.4, 2.3 * n_rows + 0.6), layout='constrained', squeeze=False)
    fig.suptitle('Test Verisi Grad-CAM Odak Haritaları (forward_features) — Örnek Lezyonlar',
                 fontsize=10.5, fontweight='bold', color=NAVY)

    for r, (rel_path, truth) in enumerate(picked):
        img = open_rgb(data_dir / 'test' / rel_path)
        ax0 = axes[r, 0]
        ax0.imshow(img)
        ax0.set_xticks([])
        ax0.set_yticks([])
        pat_name = Path(rel_path).stem
        ax0.set_ylabel(f'Gerçek: {truth}\n({pat_name})', fontsize=7.5, fontweight='bold', color=NAVY)
        if r == 0:
            ax0.set_title('Orijinal Görüntü', fontsize=8.5, fontweight='bold', color=NAVY)

        for c_idx, (spec, model, preprocess, tfm) in enumerate(loaded_models, start=1):
            tensor = tfm(img).unsqueeze(0).to(device).requires_grad_()
            heat, pred_idx, score, _ = explain(model, tensor, img.size, preprocess, None)
            ax = axes[r, c_idx]
            ax.imshow(img)
            ax.imshow(heat, cmap='inferno', vmin=0, vmax=1, alpha=0.6 * heat)
            ax.set_xticks([])
            ax.set_yticks([])
            if r == 0:
                ax.set_title(f'{spec["label"]}\n(224×224 • Grad-CAM)', fontsize=8.5, fontweight='bold', color=NAVY)
            pred_lbl = classes[pred_idx]
            clr = '#0f766e' if pred_lbl == truth else '#b91c1c'
            ax.set_xlabel(f'Tahmin: {pred_lbl} (%{score * 100:.1f})', fontsize=7.5, fontweight='bold', color=clr)

    fig.savefig(out_path, dpi=200, facecolor='white')
    plt.close(fig)



def plot_per_class_f1_bars(eval_results: dict, ensemble: dict | None, classes, out_path: Path):
    _style_axes()
    series = []
    palette = [BLUE, TEAL, ORANGE, RED]
    for spec in VARIANT_SPECS:
        r = eval_results.get(spec['key'])
        if r and r['finished']:
            series.append((spec['label'], [r['test']['per_class'][c]['f1'] * 100 for c in classes]))
    if ensemble is not None:
        series.append(("3'lü Ensemble", [ensemble['test']['per_class'][c]['f1'] * 100 for c in classes]))

    fig, ax = plt.subplots(figsize=(7.4, 3.6), layout='constrained')
    if not series:
        ax.axis('off')
        ax.text(0.5, 0.5, 'Sınıf bazlı F1 için tamamlanmış model bekleniyor.', ha='center', va='center')
        fig.savefig(out_path, dpi=200, facecolor='white')
        plt.close(fig)
        return

    x = np.arange(len(classes))
    n_s = len(series)
    w = 0.78 / n_s
    for idx, (lbl, vals) in enumerate(series):
        offset = (idx - (n_s - 1) / 2) * w
        bars = ax.bar(x + offset, vals, w, label=lbl, color=palette[idx % len(palette)])
        ax.bar_label(bars, fmt='%.1f', fontsize=6.6, fontweight='bold', padding=2)

    ax.set_xticks(x, classes, fontsize=9, fontweight='bold')
    ax.set_ylim(0, 106)
    ax.set_ylabel('F1-Skoru (%)', fontsize=8.8, fontweight='bold')
    ax.set_title('Sınıf Bazında Test F1-Skoru Kıyaslaması (%)', fontsize=9.8, fontweight='bold', color=NAVY)
    ax.grid(axis='y', alpha=0.25)
    ax.legend(ncol=min(4, n_s), fontsize=7.5, loc='upper right', framealpha=0.95)
    fig.savefig(out_path, dpi=200, facecolor='white')
    plt.close(fig)


def plot_confidence_calibration(pred_df: pd.DataFrame, model_label: str, out_path: Path):
    _style_axes()
    ok = pred_df['true_label'] == pred_df['predicted_label']
    bins = [
        ('< 0.50', pred_df['confidence'] < 0.5),
        ('0.50–0.70', (pred_df['confidence'] >= 0.5) & (pred_df['confidence'] < 0.7)),
        ('0.70–0.90', (pred_df['confidence'] >= 0.7) & (pred_df['confidence'] < 0.9)),
        ('≥ 0.90', pred_df['confidence'] >= 0.9),
    ]
    labels = [b[0] for b in bins]
    accs = [float(ok[m].mean() * 100) if m.any() else 0.0 for _, m in bins]
    counts = [int(m.sum()) for _, m in bins]

    fig, ax = plt.subplots(figsize=(5.6, 3.2), layout='constrained')
    colors = [RED if a < 60 else (ORANGE if a < 80 else GREEN) for a in accs]
    bars = ax.bar(labels, accs, width=0.55, color=colors)
    ax.bar_label(bars, labels=[f'%{a:.1f}\n(N={n})' for a, n in zip(accs, counts)], fontsize=7.5, fontweight='bold', padding=3)
    ax.set_ylim(0, 112)
    ax.set_ylabel('Gerçekleşen Doğruluk (%)', fontsize=8.5, fontweight='bold')
    ax.set_title(f'Güven Skoru Kalibrasyonu — {model_label}\n(Doğru Ort: {ok.mean() and pred_df.loc[ok, "confidence"].mean():.2f} | Hatalı Ort: {(~ok).any() and pred_df.loc[~ok, "confidence"].mean():.2f})',
                 fontsize=8.8, fontweight='bold', color=NAVY)
    ax.grid(axis='y', alpha=0.25)
    fig.savefig(out_path, dpi=200, facecolor='white')
    plt.close(fig)
