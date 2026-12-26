"""Read recorded notebook outputs, never execute cells."""
import base64
import json
import re
from pathlib import Path
from functools import lru_cache

ROOT = Path(__file__).resolve().parent
LABELS = json.loads((ROOT / 'class_names.json').read_text())
MODELS = ['Baseline CNN', 'ResNet50', 'EfficientNetB0']


@lru_cache(maxsize=1)
def results():
    cells = json.loads((ROOT / 'plant_disease_detection.ipynb').read_text('utf8'))['cells']

    def output(i):
        return '\n'.join(''.join(o.get('text', o.get('data', {}).get('text/plain', [])))
                         for o in cells[i]['outputs'])

    def figures(i):
        return [o['data']['image/png'] for o in cells[i]['outputs']
                if 'image/png' in o.get('data', {})]

    counts = dict(re.findall(r'^(\w+)\s+(\d+)\s*$', output(6), re.M))
    counts = {k: int(v) for k, v in counts.items() if k in LABELS}
    if sorted(counts) != LABELS or sum(counts.values()) != 20624:
        raise ValueError("Notebook classes or counts differ from deployment labels.")
    scores, curves = {}, {}
    for i, key in enumerate(['cnn', 'resnet50', 'efficientnetb0']):
        row = re.search(r'\d\s+' + key + r'((?:\s+0\.\d+){5})', output(27))
        scores[MODELS[i]] = list(map(float, row[1].split()))
        epochs = re.findall(r'accuracy: ([\d.]+) - loss: ([\d.]+) - val_accuracy: ([\d.]+) - val_loss: ([\d.]+)', output(21+i*2))
        curves[MODELS[i]] = [list(map(float, e)) for e in epochs]
    return counts, scores, curves, [base64.b64decode(x) for x in figures(27)[:6:2]], figures(13)[0]
