import csv
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def read_history(path):
    with Path(path).open(encoding='utf-8') as file:
        rows = list(csv.DictReader(file))
    return {key: [float(row[key]) for row in rows] for key in rows[0]}


def plot_history(history_csv, out_png, title='', events=None):
    h = read_history(history_csv)
    epochs = h['epoch']
    events = events or []
    fig, axes = plt.subplots(1, 3, figsize=(15, 5.1 if events else 4.6), layout='constrained')
    for idx, (ax, (key, name)) in enumerate(zip(axes, [('loss', 'Loss'), ('accuracy', 'Accuracy'), ('macro_f1', 'Macro-F1')])):
        ax.plot(epochs, h[f'train_{key}'], label='Train', marker='o', ms=3)
        ax.plot(epochs, h[f'val_{key}'], label='Validation', marker='o', ms=3)
        if key != 'loss':
            ax.set_ylim(0, 1.02)
        else:
            best = min(range(len(epochs)), key=lambda i: h['val_loss'][i])
            ax.axvline(epochs[best], color='gray', ls=':', lw=1, label=f'En düşük val loss (ep {int(epochs[best])})')
        for event in events:
            ep = event['epoch']
            ax.axvline(ep, color='#d62728', ls='--', lw=1.2, alpha=0.85,
                       label=event['label'] if idx == 0 else None)
            if idx == 0:
                ymin, ymax = ax.get_ylim()
                ax.text(ep + 0.8, ymax - (ymax - ymin) * 0.06, f'ep {ep}',
                        color='#d62728', fontsize=8, fontweight='bold', va='top')
        ax.set(xlabel='Epoch', title=f'{title} · {name}')
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    last_epoch = int(epochs[-1])
    lines = [
        f'Son Epoch ({last_epoch}): '
        f'Train [Loss: {h["train_loss"][-1]:.4f}, Acc: {h["train_accuracy"][-1]:.4f}, F1: {h["train_macro_f1"][-1]:.4f}] | '
        f'Val [Loss: {h["val_loss"][-1]:.4f}, Acc: {h["val_accuracy"][-1]:.4f}, F1: {h["val_macro_f1"][-1]:.4f}]'
    ]
    for event in events:
        if event.get('note'):
            lines.append(event['note'])
    fig.supxlabel('\n'.join(lines), fontsize=9, color='#333333')
    fig.savefig(out_png, dpi=170)
    plt.close(fig)
