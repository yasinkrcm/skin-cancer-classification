"""Veri analizi: sınıf dağılımı, metadata, görüntü istatistikleri, sızıntı kontrolü, klinik bağlam.

Ham veri:    python analyze_data.py --source skin-cancer
Bölünmüş:    python analyze_data.py --dataset Dataset      (split.py'den sonra)
Çıktı:       output/analysis/ (PNG grafikler + analysis_report.md)
"""
import argparse
import random
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from class_info import DISCLAIMER, info, risk_label
from image_files import iter_scans, open_rgb
from metadata import find_metadata, load_table, safe_label


def savefig(fig, path):
    fig.savefig(path, dpi=170)
    plt.close(fig)


def class_distribution(df, out, md):
    counts = df['label'].value_counts()
    ratio = counts.max() / counts.min()
    fig, ax = plt.subplots(figsize=(8, 4.5), layout='constrained')
    bars = ax.bar(counts.index, counts.values, color=plt.cm.tab10.colors[:len(counts)])
    ax.bar_label(bars, labels=[f'{v} (%{100 * v / len(df):.1f})' for v in counts.values], fontsize=8)
    ax.set(title='Sınıf dağılımı', ylabel='Görüntü sayısı')
    savefig(fig, out / 'class_distribution.png')
    md += ['## 1. Sınıf dağılımı', '', f'Toplam **{len(df)}** görüntü, **{counts.size}** sınıf. '
           f'Dengesizlik oranı (en büyük / en küçük): **{ratio:.1f}×**.', '',
           '| Sınıf | Ad | Risk | N | % |', '|---|---|---|---:|---:|']
    for c, n in counts.items():
        md.append(f'| {c} | {info(c)["tr"]} | {risk_label(c)} | {n} | {100 * n / len(df):.1f} |')
    md += ['', '![dağılım](class_distribution.png)', '']
    small = counts[counts * 0.15 < 20]
    if len(small):
        md += [f'> ⚠ %15 val/test payında 20\'den az görüntü düşecek sınıflar: {", ".join(f"{c} ({n})" for c, n in small.items())}. '
               'Bu sınıfların val/test metrikleri güvenilmez olur. Seçenekler: sınıfı dışlamak (`split.py --exclude-classes`), '
               'sınıfları birleştirmek veya sonucu bu kısıtla birlikte raporlamak.', '']
    if ratio > 5:
        md += [f'> Güçlü dengesizlik var. Accuracy yanıltıcı olur (hep çoğunluk sınıfını tahmin eden model '
               f'%{100 * counts.max() / len(df):.0f} doğruluk alır). Macro-F1, balanced accuracy ve sınıf bazında duyarlılık raporlanmalı; '
               f'`--class-weights sqrt` veya `balanced` önerilir.', '']


def metadata_plots(df, out, md):
    md += ['## 2. Metadata analizi', '']
    if 'group' in df and df['group'].nunique() < len(df):
        per = df.groupby('group').size()
        md += [f'- Benzersiz lezyon/hasta grubu: **{per.size}**, görüntü başına ortalama {per.mean():.2f}. '
               f'Birden fazla görüntüsü olan grup: **{(per > 1).sum()}**.']
    age_col = next((c for c in df.columns if c.lower() == 'age'), None)
    sex_col = next((c for c in df.columns if c.lower() in ('sex', 'gender')), None)
    loc_col = next((c for c in df.columns if c.lower() in ('localization', 'location', 'anatom_site_general', 'region')), None)
    if age_col:
        fig, ax = plt.subplots(figsize=(9, 4.5), layout='constrained')
        data = [df.loc[df['label'] == c, age_col].dropna() for c in sorted(df['label'].unique())]
        ax.boxplot(data, tick_labels=sorted(df['label'].unique()))
        ax.set(title='Sınıfa göre yaş dağılımı', ylabel='Yaş')
        savefig(fig, out / 'age_by_class.png')
        med = df.groupby('label')[age_col].median().sort_values()
        md += [f'- Yaş: ortalama {df[age_col].mean():.1f}, eksik değer {int(df[age_col].isna().sum())}. Sınıf medyanları: '
               + ', '.join(f'{c} {v:.0f}' for c, v in med.items())
               + f'. En genç grup {med.index[0]}, en yaşlı grup {med.index[-1]}; yaş sınıfı ayırt etmeye kısmen yardım eder.', '', '![yaş](age_by_class.png)', '']
    for col, name, fname in [(sex_col, 'Cinsiyet', 'sex_by_class.png'), (loc_col, 'Vücut bölgesi', 'localization_by_class.png')]:
        if col:
            tab = pd.crosstab(df['label'], df[col].fillna('unknown'), normalize='index')
            fig, ax = plt.subplots(figsize=(10, 4.8), layout='constrained')
            tab.plot(kind='bar', stacked=True, ax=ax, colormap='tab20', width=0.85)
            ax.set(title=f'Sınıfa göre {name.lower()} oranı', ylabel='Oran', xlabel='')
            ax.legend(fontsize=7, bbox_to_anchor=(1.01, 1), loc='upper left')
            savefig(fig, out / fname)
            md += [f'![{name}]({fname})', '']
    for col, title in [('biopsed', 'Biyopsi ile doğrulanan'), ('smoke', 'Sigara'), ('skin_cancer_history', 'Cilt kanseri öyküsü')]:
        if col in df:
            md += [f'- {title} (`{col}`): ' + ', '.join(f'{k}: {v}' for k, v in df[col].fillna("eksik").astype(str).value_counts().items())]
    miss = df.isna().mean()
    miss = miss[miss > 0.3]
    if len(miss):
        md += ['', 'Eksik değeri %30\'dan fazla olan sütunlar: ' + ', '.join(f'{c} (%{100 * v:.0f})' for c, v in miss.items())
               + '. Eksikliğin sınıfa göre dağılımı eşit değilse (cinsiyet grafiğine bakın), bu sütunlar modele girdi yapılırsa etiket sızıntısı olur.', '']
    dxt = next((c for c in df.columns if c.lower() == 'dx_type'), None)
    if dxt:
        md += ['Teşhis yöntemi (`dx_type`): ' + ', '.join(f'{k}: {v}' for k, v in df[dxt].value_counts().items())
               + '. `histo` histopatoloji (altın standart) demektir.', '']


def image_stats(paths, labels, out, md, sample=600, seed=42):
    rng = random.Random(seed)
    idx = rng.sample(range(len(paths)), min(sample, len(paths)))
    rows = []
    for i in idx:
        image = open_rgb(paths[i])
        arr = np.asarray(image.resize((64, 64)), dtype=np.float32)
        rows.append(dict(label=labels[i], width=image.width, height=image.height, r=arr[..., 0].mean(), g=arr[..., 1].mean(), b=arr[..., 2].mean()))
    d = pd.DataFrame(rows)
    sizes = d.groupby(['width', 'height']).size().sort_values(ascending=False)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout='constrained')
    for c in sorted(d['label'].unique()):
        axes[0].scatter(d.loc[d.label == c, 'width'], d.loc[d.label == c, 'height'], s=8, alpha=.5, label=c)
    axes[0].set(title='Görüntü boyutları', xlabel='Genişlik', ylabel='Yükseklik'); axes[0].legend(fontsize=7)
    d.boxplot(column=['r', 'g', 'b'], ax=axes[1], grid=False)
    axes[1].set(title='Kanal ortalamaları (parlaklık/renk değişimi)')
    savefig(fig, out / 'image_stats.png')
    md += ['## 3. Görüntü istatistikleri', '', f'Rastgele {len(d)} görüntü incelendi. En sık boyut: **{sizes.index[0][0]}×{sizes.index[0][1]}** '
           f'({100 * sizes.iloc[0] / len(d):.0f}%). Farklı boyut sayısı: {len(sizes)}. '
           'Eğitimde en-boy oranı korunarak siyah kenarlıkla kareye tamamlanır (letterbox).', '', '![stats](image_stats.png)', '']


def sample_grid(paths, labels, out, md, per_class=6, seed=42):
    rng = random.Random(seed)
    classes = sorted(set(labels))
    fig, axes = plt.subplots(len(classes), per_class, figsize=(2 * per_class, 2 * len(classes)), layout='constrained', squeeze=False)
    for r, c in enumerate(classes):
        pool = [p for p, l in zip(paths, labels) if l == c]
        pick = rng.sample(pool, min(per_class, len(pool)))
        for k in range(per_class):
            ax = axes[r, k]; ax.set_axis_off()
            if k < len(pick):
                ax.imshow(open_rgb(pick[k]))
            if k == 0:
                ax.set_title(c, loc='left', fontsize=10, fontweight='bold')
    savefig(fig, out / 'samples.png')
    md += ['## 4. Örnek görüntüler', '', '![örnekler](samples.png)', '']


def leakage_demo(df, out, md, seed=42):
    if 'group' not in df or df['group'].nunique() == len(df):
        return
    rng = np.random.default_rng(seed)
    order = rng.permutation(len(df))
    cut = int(len(df) * .85)
    train_groups = set(df['group'].iloc[order[:cut]])
    leaked = df['group'].iloc[order[cut:]].isin(train_groups).mean()
    md += ['## 5. Veri sızıntısı (leakage) riski', '',
           f'Aynı lezyonun birden çok fotoğrafı var. Görüntü düzeyinde rastgele %85/%15 bölmede test görüntülerinin **%{100 * leaked:.1f}**\'ının '
           'lezyonu eğitim kümesinde de bulunur; bu, test sonuçlarını şişirir. `split.py` grup (lezyon) bütünlüğünü koruyarak bölmeyi yapar, '
           'böylece aynı lezyon yalnızca tek bir bölümde yer alır.', '']


def clinical_context(classes, md):
    md += ['## 6. Anlam ve klinik bağlam', '', '| Kod | Ad | Risk | Açıklama |', '|---|---|---|---|']
    for c in classes:
        d = info(c)
        md.append(f'| {c} | {d["tr"]} ({d["en"]}) | {risk_label(c)} | {d["note"]} |')
    md += ['', '**Hata maliyeti.** Malign bir lezyonu iyi huylu sanmak (yanlış negatif) hastaya zarar verir; iyi huylu bir lezyonu '
           'şüpheli sanmak (yanlış pozitif) ise gereksiz biyopsiye yol açar. Bu yüzden malign/kanser öncesi sınıfların (MEL, BCC, SCC, ACK vb.) duyarlılığı (recall) ayrıca izlenir.',
           '', f'> {DISCLAIMER}', '']


def analyze_raw(args, out, md):
    meta = find_metadata(args.source, args.metadata, args.image_col, args.label_col, args.group_col)
    if meta:
        df, missing = load_table(args.source, meta)
        df['label'] = df['label'].map(safe_label)
        md += [f'Kaynak: `{args.source}` · metadata: `{meta["path"].name}` · eşleşmeyen satır: {missing}', '']
        paths, labels = list(df['path']), list(df['label'])
    else:
        paths, labels = [], []
        for folder in sorted(p for p in args.source.iterdir() if p.is_dir() and not p.name.startswith('.')):
            for p in iter_scans(folder):
                paths.append(p); labels.append(folder.name)
        df = pd.DataFrame({'label': labels, 'path': paths})
        md += [f'Kaynak: `{args.source}` (klasör düzeni, metadata yok)', '']
    class_distribution(df, out, md)
    metadata_plots(df, out, md)
    image_stats(paths, labels, out, md)
    sample_grid(paths, labels, out, md)
    leakage_demo(df, out, md)
    clinical_context(sorted(set(labels)), md)


def analyze_split(args, out, md):
    root = args.dataset
    rows = [dict(split=s, label=d.name, path=p) for s in ('train', 'validation', 'test') for d in sorted((root / s).iterdir()) if d.is_dir() for p in iter_scans(d)]
    df = pd.DataFrame(rows)
    tab = df.pivot_table(index='label', columns='split', values='path', aggfunc='count', fill_value=0)[['train', 'validation', 'test']]
    tab['toplam'] = tab.sum(axis=1)
    tab.loc['TOPLAM'] = tab.sum()
    fig, ax = plt.subplots(figsize=(9, 4.5), layout='constrained')
    tab.drop('TOPLAM').drop(columns='toplam').plot(kind='bar', stacked=True, ax=ax, color=['#2a9d8f', '#e9c46a', '#e76f51'])
    ax.set(title='Bölümlere göre sınıf dağılımı', ylabel='Görüntü', xlabel='')
    savefig(fig, out / 'split_distribution.png')
    md += ['## Bölme dağılımı', '', tab.to_markdown(), '', '![bölme](split_distribution.png)', '']
    manifest = root / 'split_manifest.csv'
    if manifest.exists():
        m = pd.read_csv(manifest)
        m = m[m['split'].notna() & (m['split'] != '')]
        if 'group' in m and m['group'].notna().any():
            overlap = m.groupby('group')['split'].nunique()
            bad = int((overlap > 1).sum())
            md += [f'**Sızıntı kontrolü:** {overlap.size} grubun {bad} tanesi birden çok bölümde → ' + ('✅ sızıntı yok.' if bad == 0 else '❌ SIZINTI VAR!'), '']
    small = tab.drop('TOPLAM')[['validation', 'test']].min(axis=1)
    if (small < 20).any():
        md += [f'> Uyarı: val/test içinde 20\'den az görüntüsü olan sınıf var: {", ".join(small[small < 20].index)}. Bu sınıfların metrikleri kararsız olur.', '']


def main():
    parser = argparse.ArgumentParser(description='Veri analizi ve rapor.')
    parser.add_argument('--source', type=Path, help='Ham veri klasörü.')
    parser.add_argument('--dataset', type=Path, help='split.py çıktısı (Dataset).')
    parser.add_argument('--output', type=Path, default=Path('output/analysis'))
    parser.add_argument('--metadata', type=Path)
    parser.add_argument('--image-col'); parser.add_argument('--label-col'); parser.add_argument('--group-col')
    args = parser.parse_args()
    if not args.source and not args.dataset:
        parser.error('--source veya --dataset verin.')
    md = ['# Veri analizi raporu', '']
    if args.source:
        args.output.mkdir(parents=True, exist_ok=True)
        analyze_raw(args, args.output, md)
    if args.dataset:
        args.output.mkdir(parents=True, exist_ok=True)
        analyze_split(args, args.output, md)
    name = 'analysis_report.md' if args.source else 'split_report.md'  # --dataset ilk raporun üzerine yazmasın
    (args.output / name).write_text('\n'.join(md), encoding='utf-8')
    print(f'Rapor: {args.output / name}')


if __name__ == '__main__':
    try:
        main()
    except (OSError, ValueError, KeyError) as error:
        raise SystemExit(f'Hata: {error}')