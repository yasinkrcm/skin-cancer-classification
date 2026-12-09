import argparse
import csv
import hashlib
import json
import shutil
from collections import defaultdict
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp

from image_files import class_dirs, iter_scans, open_rgb, write_csv
from metadata import find_metadata, load_table, safe_label

SPLITS = ('train', 'validation', 'test')
RATIOS = np.array([0.70, 0.15, 0.15])
BUSI_CLASSES = {'benign', 'malignant', 'normal'}


def find_source(root):
    if not root.is_dir():
        raise ValueError(f'BUSI klasörü bulunamadı: {root}')
    candidates = [root, *class_dirs(root)]
    matches = [p for p in candidates if BUSI_CLASSES <= {d.name.lower() for d in class_dirs(p)}]
    if len(matches) > 1:
        raise ValueError('Birden fazla BUSI kökü bulundu. --source ile sınıf klasörlerinin üstünü seçin.')
    if matches:
        return matches[0]
    if len([d for d in class_dirs(root) if any(iter_scans(d))]) >= 2:
        return root
    raise ValueError('Sınıf klasörleri bulunamadı. --source ile benign, malignant ve normal klasörlerinin üstünü seçin.')


def patient_ids(csv_path, scans):
    if csv_path is None:
        return {}
    mapping = {}
    with csv_path.open(newline='', encoding='utf-8-sig') as file:
        reader = csv.DictReader(file)
        if not {'relative_path', 'patient_id'} <= set(reader.fieldnames or []):
            raise ValueError('Hasta CSV başlıkları relative_path,patient_id olmalı.')
        for row in reader:
            name = (row['relative_path'] or '').strip().replace('\\', '/').removeprefix('./')
            patient = (row['patient_id'] or '').strip()
            if not name or not patient or name in mapping:
                raise ValueError(f'Eksik veya tekrarlanan hasta CSV kaydı: {row}')
            mapping[name] = patient
    missing = {name for name, _ in scans} - mapping.keys()
    if missing:
        examples = ', '.join(sorted(missing)[:5])
        raise ValueError(f'{len(missing)} görüntünün hasta kimliği eksik. Örnek: {examples}')
    return mapping


def split_groups(groups, classes, seed):
    """Assign groups intact while minimizing deviations from class and total targets."""
    if not groups:
        raise ValueError('Filtreleme sonrası bölünebilir görüntü kalmadı.')
    rng = np.random.default_rng(seed)
    class_index = {name: i for i, name in enumerate(classes)}
    bins = defaultdict(list)
    for items in groups.values():
        counts = np.bincount([class_index[label] for _, label in items], minlength=len(classes))
        bins[tuple(counts)].append(items)
    signatures = sorted(bins)
    counts = np.array(signatures, dtype=float)
    counts = np.column_stack((counts, counts.sum(axis=1)))
    capacities = np.array([len(bins[key]) for key in signatures])
    totals = capacities @ counts
    targets = RATIOS[:, None] * totals

    # Integer variables count groups per signature and split. Continuous variables
    # capture absolute deviations from the desired class and total image counts.
    n_splits = len(SPLITS)
    n_signatures = len(signatures)
    n_counts = counts.shape[1]
    n_assign = n_splits * n_signatures
    n_dev = n_splits * n_counts
    n_vars = n_assign + 2 * n_dev
    conserve = np.zeros((n_signatures, n_vars))
    balance = np.zeros((n_dev, n_vars))
    for i in range(n_splits):
        columns = slice(i * n_signatures, (i + 1) * n_signatures)
        rows = slice(i * n_counts, (i + 1) * n_counts)
        conserve[:, columns] = np.eye(n_signatures)
        balance[rows, columns] = counts.T
    coverage = balance.reshape(n_splits, n_counts, n_vars)[:, :len(classes), :].reshape(-1, n_vars).copy()
    balance[:, n_assign:n_assign + n_dev] = np.eye(n_dev)
    balance[:, n_assign + n_dev:] = -np.eye(n_dev)
    weights = np.ones(n_counts)
    weights[-1] = 2.0
    objective = np.r_[np.zeros(n_assign), np.tile(weights, 2 * n_splits)]
    solution = milp(
        objective,
        integrality=np.r_[np.ones(n_assign), np.zeros(2 * n_dev)],
        bounds=Bounds(0, np.inf),
        constraints=[
            LinearConstraint(conserve, capacities, capacities),
            LinearConstraint(balance, targets.ravel(), targets.ravel()),
            LinearConstraint(coverage, 1, np.inf),
        ],
        options={'time_limit': 30},
    )
    if solution.x is None:
        raise ValueError('Her sınıfa üç bölümde de yerleştirilebilecek yeterli bağımsız görüntü veya hasta bulunamadı.')
    allocation = solution.x[:n_assign].reshape(n_splits, n_signatures).round().astype(int)
    if (allocation < 0).any() or not np.array_equal(allocation.sum(axis=0), capacities):
        raise RuntimeError('Geçerli bir bölme hesaplanamadı.')
    if ((allocation @ counts)[:, :len(classes)] < 1).any():
        raise RuntimeError('Bazı sınıflar üç bölüme dağıtılamadı.')
    assignments = {}
    for j, key in enumerate(signatures):
        candidates = bins[key]
        order = rng.permutation(len(candidates))
        start = 0
        for split, size in zip(SPLITS, allocation[:, j]):
            for idx in order[start:start + size]:
                for name, _ in candidates[idx]:
                    assignments[name] = split
            start += size
    return assignments


def collect_scans(args):
    """(source, scans, patients, layout) döner. scans: [(kaynağa göre yol, sınıf)]."""
    root = args.source.resolve()
    meta = None
    if args.layout in ('auto', 'metadata'):
        meta = find_metadata(root, args.metadata, args.image_col, args.label_col, args.group_col)
        if meta is None and args.layout == 'metadata':
            raise ValueError('Görüntü adı ve etiket sütunları olan bir metadata CSV bulunamadı. '
                             '--metadata, --image-col ve --label-col seçeneklerini kullanın.')
    if meta is not None:
        table, missing = load_table(root, meta)
        if missing:
            print(f'Uyarı: metadata içinde {missing} satırın görüntüsü bulunamadı, atlandı.')
        scans = sorted((p.relative_to(root).as_posix(), safe_label(label)) for p, label in zip(table['path'], table['label']))
        lookup = dict(zip((p.relative_to(root).as_posix() for p in table['path']), table['group']))
        patients = lookup if meta['group'] else {}
        print(f'Düzen: metadata ({meta["path"].name}) | görüntü={meta["image"]} etiket={meta["label"]} '
              f'grup={meta["group"] or "yok (görüntü düzeyinde bölme)"}')
        return root, scans, patients, 'metadata'
    source = find_source(root)
    scans = sorted(
        (p.relative_to(source).as_posix(), folder.name)
        for folder in class_dirs(source)
        for p in iter_scans(folder)
    )
    return source, scans, patient_ids(args.patient_csv, scans), 'folders'


def run(args):
    source, scans, patients, layout = collect_scans(args)
    output = args.output.resolve()
    if output == source or source in output.parents:
        raise ValueError('Çıktı klasörünü veri kaynağının dışında seçin.')
    if output.exists():
        raise FileExistsError(f'{output} zaten var. Farklı bir --output seçin.')
    if args.exclude_classes:
        drop = {c.lower() for c in args.exclude_classes}
        removed = [label for _, label in scans if label.lower() in drop]
        scans = [(n, l) for n, l in scans if l.lower() not in drop]
        patients = {n: g for n, g in patients.items() if n in {x for x, _ in scans}}
        print(f'Dışlanan sınıflar {sorted(drop)}: {len(removed)} görüntü çıkarıldı.')
    classes = sorted({label for _, label in scans})
    if len(classes) < 2 or (BUSI_CLASSES & {c.lower() for c in classes} and not BUSI_CLASSES <= {c.lower() for c in classes}):
        raise ValueError('En az iki dolu sınıf gerekli.')

    by_pixels = defaultdict(list)
    for name, label in scans:
        image = open_rgb(source / name)
        digest = hashlib.sha256(f'{image.width}x{image.height}:'.encode() + image.tobytes()).hexdigest()
        by_pixels[digest].append((name, label))

    # Exact duplicates can link two IDs. Merge those IDs transitively before splitting.
    parents = {patient: patient for patient in patients.values()}

    def representative(patient):
        while parents[patient] != patient:
            parents[patient] = parents[parents[patient]]
            patient = parents[patient]
        return patient

    if patients:
        for records in by_pixels.values():
            first = representative(patients[records[0][0]])
            for name, _ in records[1:]:
                parents[representative(patients[name])] = first

    groups = defaultdict(list)
    manifest = []
    for digest, records in sorted(by_pixels.items()):
        conflict = len({label for _, label in records}) > 1
        for i, (name, label) in enumerate(records):
            status = 'conflicting_labels' if conflict else ('duplicate' if i else 'included')
            if status == 'included':
                key = representative(patients[name]) if patients else digest
                groups[key].append((name, label))
            manifest.append({'relative_path': name, 'class': label, 'status': status, 'pixel_sha256': digest,
                             'group': patients.get(name, '')})

    assignments = split_groups(groups, classes, args.seed)
    summary = {
        'seed': args.seed,
        'unit': 'patient_group' if patients else 'image',
        'layout': layout,
        'group_source': 'lesion_id/patient_id' if patients else 'yok',
        'ratios': dict(zip(SPLITS, RATIOS.tolist())),
        'raw_images': len(scans),
        'duplicate_images_excluded': sum(row['status'] == 'duplicate' for row in manifest),
        'conflicting_images_excluded': sum(row['status'] == 'conflicting_labels' for row in manifest),
        'counts': {split: dict.fromkeys(classes, 0) for split in SPLITS},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    # A failed copy cannot leave a partially populated Dataset directory.
    with TemporaryDirectory(prefix='.busi-split-', dir=output.parent) as temporary:
        staging = Path(temporary) / 'dataset'
        for split in SPLITS:
            for label in classes:
                (staging / split / label).mkdir(parents=True)
        for row in sorted(manifest, key=lambda item: item['relative_path']):
            name = row['relative_path']
            split = assignments.get(name, '')
            row['split'] = split
            if split:
                summary['counts'][split][row['class']] += 1
                destination = staging / split / row['class'] / Path(name).name
                destination.parent.mkdir(parents=True, exist_ok=True)
                if destination.exists():
                    raise ValueError(f'Aynı dosya adı birden çok kaynakta var: {destination.name}')
                shutil.copy2(source / name, destination)
        write_csv(staging / 'split_manifest.csv', ['relative_path', 'class', 'status', 'pixel_sha256', 'group', 'split'],
                  sorted(manifest, key=lambda item: item['relative_path']))
        (staging / 'split_summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
        if output.exists():
            raise FileExistsError(output)
        staging.rename(output)
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f'Dataset: {output}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Görüntüleri %70 train / %15 validation / %15 test ayır (grup/lezyon bütünlüğüyle).')
    parser.add_argument('--source', type=Path, default=Path('skin-cancer'))
    parser.add_argument('--layout', choices=['auto', 'folders', 'metadata'], default='auto')
    parser.add_argument('--metadata', type=Path, help='Metadata CSV yolu (boşsa kaynakta otomatik aranır).')
    parser.add_argument('--image-col', help='CSV görüntü adı sütunu (ör. image_id).')
    parser.add_argument('--label-col', help='CSV etiket sütunu (ör. dx).')
    parser.add_argument('--exclude-classes', nargs='+', help='Bölmeden çıkarılacak sınıflar (ör. MEL: çok az örnek).')
    parser.add_argument('--group-col', help='CSV grup sütunu: lesion_id veya patient_id. Aynı gruptaki görüntüler tek bölümde kalır.')
    parser.add_argument('--output', type=Path, default=Path('Dataset'))
    parser.add_argument('--patient-csv', type=Path, help='İsteğe bağlı: relative_path,patient_id')
    parser.add_argument('--seed', type=int, default=42)
    try:
        run(parser.parse_args())
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f'Hata: {error}\n')