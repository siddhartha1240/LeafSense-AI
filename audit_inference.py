"""Offline, read-only evaluation. No training or automatic downloads."""
import argparse
import csv
import hashlib
import io
import json
import time
from collections import Counter
from pathlib import Path
from zipfile import ZipFile

from PIL import Image
from crops import CROPS, INDICES, OPTIONS, ranked_indices
from evidence import LABELS, results


def fingerprint(data):
    with Image.open(io.BytesIO(data)) as raw:
        image = raw.convert('RGB')
        return hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()


def reconstruct(archive, manifest):
    """Reproduce notebook cells 4, 6 and 8, including their file order."""
    from sklearn.model_selection import train_test_split

    seen = {}
    conflicts = set()
    duplicates = 0
    for name in sorted(archive.namelist()):
        parts = name.split('/')
        if (len(parts) != 3 or parts[0] != 'PlantVillage' or
                Path(name).suffix.lower() not in ('.png', '.jpg', '.jpeg')):
            continue
        digest = fingerprint(archive.read(name))
        if digest in seen:
            duplicates += 1
            if seen[digest].split('/')[1] != parts[1]:
                conflicts.add(digest)
            continue
        seen[digest] = name
    names = [name for key, name in seen.items() if key not in conflicts]
    if (Counter(n.split('/')[1] for n in names) != results()[0] or
            duplicates != 14 or conflicts):
        raise ValueError('Archive did not reproduce the recorded cleaning results.')

    def split(items, ratio):
        return train_test_split(items, test_size=ratio, random_state=42,
                                stratify=[n.split('/')[1] for n in items])

    train, rest = split(names, .4)
    validation, test = split(rest, .5)
    if (len(train), len(validation), len(test)) != (12374, 4125, 4125):
        raise ValueError('Unexpected split sizes.')
    for key, subset in [('train', train), ('validation', validation), ('test', test)]:
        counts = Counter(n.split('/')[1] for n in subset)
        print(key, [counts[label] for label in LABELS])
    print('Original duplicates:', duplicates, 'conflicting groups:', len(conflicts))
    with manifest.open('x', encoding='utf8') as out:
        json.dump(dict(test=test, hashes=list(seen)), out)


def compare(model, data):
    """Run cell 16 + argmax independently of the full app and old Pillow path."""
    from engine import analyse, decode, model_input
    import numpy as np
    import tensorflow as tf
    from PIL import ImageOps

    raw = tf.io.decode_image(data, channels=3, expand_animations=False)
    ref = tf.image.resize(raw, (224, 224)) / 255.
    expected = model(ref[None], training=False).numpy()[0]
    image = decode(data)
    np.testing.assert_array_equal(model_input(image)[0], ref)
    result, _ = analyse(model, image)
    diff = float(np.max(np.abs(result['p'] - expected)))
    if result['i'] != expected.argmax() or diff > 1e-6:
        raise ValueError(f'Notebook and app differ by {diff}')
    with Image.open(io.BytesIO(data)) as source:
        previous = ImageOps.exif_transpose(source).convert('RGB')
        old = model(model_input(previous), training=False).numpy()[0]
    return result, old, diff


def evaluate(archive, manifest, limit, extra):
    from engine import load
    model = load()
    meta = json.loads(manifest.read_text(encoding='utf8'))
    counts = Counter()
    rows = []
    for name in meta['test']:
        label = name.split('/')[1]
        if counts[label] >= limit:
            continue
        counts[label] += 1
        result, old, diff = compare(model, archive.read(name))
        true, actual, previous = LABELS.index(label), result['i'], int(old.argmax())
        rows.append((true, actual, previous, diff))
        if actual != true:
            print('Miss', name, '=>', LABELS[actual])
        if len(rows) % 30 == 0:
            print('Checked', len(rows), flush=True)
    for crop in OPTIONS:
        subset = [row for row in rows if row[0] in INDICES[crop]]
        print(crop, 'n', len(subset), 'crop correct', sum(CROPS[t] == CROPS[a] for t,a,_,_ in subset),
              'joint correct', sum(t == a for t,a,_,_ in subset),
              'previous joint correct', sum(t == old for t,_,old,_ in subset))
    print('Changed winners', sum(a != prev for _,a,prev,_ in rows),
          'max app vs notebook delta', max(row[3] for row in rows))
    for path in extra:
        data = path.read_bytes()
        result, old, diff = compare(model, data)
        print(path.name, 'exact dataset duplicate', fingerprint(data) in meta['hashes'],
              'previous', LABELS[old.argmax()], float(old.max()), 'max delta', diff)
        print(sorted(zip(LABELS, result['p']), key=lambda pair: -pair[1])[:5])


def replay(archive, manifest, output):
    """Score the reconstructed test set. Compare true and predicted joint labels."""
    from engine import decode, load, model_input
    import numpy as np
    import tensorflow as tf

    names = json.loads(manifest.read_text(encoding='utf8'))['test']
    if len(set(names)) != 4125 or len(names) != 4125:
        raise ValueError('Expected 4,125 distinct held-out paths.')
    model = load()
    # Keep all the data. Evaluate potato first for a separate crop breakdown.
    names.sort(key=lambda n: 0 if n.split('/')[1].startswith('Potato_') else 1)
    matrix = np.zeros((15,15), dtype=int)
    start = time.perf_counter()
    with output.open('x', encoding='utf8', newline='') as file:
        writer = csv.writer(file)
        writer.writerow(['source_file', 'expected', 'predicted', 'top_score',
                         'expected_score', 'runner_up', 'runner_up_score'])
        for offset in range(0, len(names), 32):
            batch = names[offset:offset+32]
            inputs = []
            for name in batch:
                data = archive.read(name)
                pixels = tf.io.decode_image(data, channels=3, expand_animations=False)
                reference = tf.image.resize(pixels, (224,224)) / 255.
                actual = model_input(decode(data))[0]
                np.testing.assert_array_equal(actual, reference)
                inputs.append(actual)
            probs = model(tf.stack(inputs), training=False).numpy()
            if (probs.shape != (len(batch), len(LABELS)) or not np.isfinite(probs).all()
                    or np.any(probs < 0) or np.any(probs > 1)):
                raise ValueError('Invalid model output')
            np.testing.assert_allclose(probs.sum(axis=1), 1, rtol=0, atol=1e-6)
            for name, p in zip(batch, probs):
                target = LABELS.index(name.split('/')[1])
                top, second = ranked_indices(p)[:2]
                if top != p.argmax():
                    raise ValueError('Ranking differs from notebook.')
                matrix[target,top] += 1
                writer.writerow([name.split('/')[-1], LABELS[target], LABELS[top], float(p[top]),
                                 float(p[target]), LABELS[second], float(p[second])])
            file.flush()
            if offset % 320 == 0 or offset == 32:
                print(int(matrix.sum()), 'images', round(time.perf_counter()-start, 1), 's', flush=True)
    print('Expected rows, predicted columns', matrix.tolist())
    print('Joint correct', matrix.trace(), '/', matrix.sum())
    recorded = Path(__file__).resolve().parent/'audit'/'notebook_confusion.csv'
    with recorded.open(encoding='utf8', newline='') as stream:
        reader = csv.reader(stream)
        header, *rows = reader
    if header[1:] != LABELS or [row[0] for row in rows] != LABELS:
        raise ValueError('Notebook matrix class order differs.')
    reference = np.array([row[1:] for row in rows], dtype=int)
    print('Cells different from notebook:', np.count_nonzero(matrix != reference))
    for crop in OPTIONS[1:]:
        ids = INDICES[crop]
        sub = matrix[np.ix_(ids,ids)]
        print(crop, 'crop correct', sub.sum(), 'joint correct', sub.trace(),
              'total', matrix[list(ids)].sum())


def check_field(directory):
    """Verify saved scores against local copies. Never download or upload photos."""
    from engine import load
    from math import isclose
    model = load()
    records = Path(__file__).resolve().parent/'audit'/'field_scores.csv'
    with records.open(encoding='utf8', newline='') as stream:
        for row in csv.DictReader(stream):
            case = row['case_id']
            data = (directory / (case + '.jpg')).read_bytes()
            if hashlib.sha256(data).hexdigest() != row['file_sha256']:
                raise ValueError(f'Unexpected image bytes for {case}')
            result, _, delta = compare(model, data)
            winner = LABELS[result['i']]
            score = result['p'][result['i']]
            consistent = winner == row['predicted'] and isclose(
                score, float(row['top_score']), abs_tol=1e-5)
            print(case, winner, score, 'max delta', delta, 'matches saved score', consistent)
            if not consistent:
                raise ValueError(f'Prediction changed for {case}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('step', choices=['split', 'evaluate', 'replay', 'field'])
    parser.add_argument('archive', type=Path, help='PlantVillage ZIP or field image directory')
    parser.add_argument('manifest', type=Path, nargs='?')
    parser.add_argument('--per-class', type=int, default=10)
    parser.add_argument('--extra', nargs='*', type=Path, default=[])
    parser.add_argument('--output', type=Path, help='New CSV path for replay')
    args = parser.parse_args()
    if args.step == 'field':
        check_field(args.archive)
        raise SystemExit
    if not args.manifest:
        parser.error('A manifest path is required for this step.')
    with ZipFile(args.archive) as dataset:
        if args.step == 'split':
            reconstruct(dataset, args.manifest)
        elif args.step == 'replay':
            if not args.output:
                parser.error('replay requires --output')
            replay(dataset, args.manifest, args.output)
        else:
            evaluate(dataset, args.manifest, args.per_class, args.extra)
