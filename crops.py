"""Crop membership and ranking in the model's original output coordinates."""
from evidence import LABELS

AUTO = 'Auto Detect'
OPTIONS = (AUTO, 'Tomato', 'Potato', 'Bell Pepper')

# Look up the exact strings, including the different underscore conventions.
# Only class_names.json defines the position of each output neuron.
_CLASSES = {
    'Tomato_Bacterial_spot': ('Tomato', 'Bacterial spot'),
    'Tomato_Early_blight': ('Tomato', 'Early blight'),
    'Tomato_Late_blight': ('Tomato', 'Late blight'),
    'Tomato_Leaf_Mold': ('Tomato', 'Leaf mold'),
    'Tomato_Septoria_leaf_spot': ('Tomato', 'Septoria leaf spot'),
    'Tomato_Spider_mites_Two_spotted_spider_mite': ('Tomato', 'Two-spotted spider mite'),
    'Tomato__Target_Spot': ('Tomato', 'Target spot'),
    'Tomato__Tomato_YellowLeaf__Curl_Virus': ('Tomato', 'Yellow leaf curl virus'),
    'Tomato__Tomato_mosaic_virus': ('Tomato', 'Mosaic virus'),
    'Tomato_healthy': ('Tomato', 'Healthy'),
    'Potato___Early_blight': ('Potato', 'Early blight'),
    'Potato___Late_blight': ('Potato', 'Late blight'),
    'Potato___healthy': ('Potato', 'Healthy'),
    'Pepper__bell___Bacterial_spot': ('Bell Pepper', 'Bacterial spot'),
    'Pepper__bell___healthy': ('Bell Pepper', 'Healthy'),
}
if len(LABELS) != len(_CLASSES) or set(LABELS) != _CLASSES.keys():
    raise ValueError("Crop guide does not match class_names.json.")

CROPS, NAMES = zip(*(_CLASSES[label] for label in LABELS))
DISPLAY = [f'{crop} · {name}' for crop, name in zip(CROPS, NAMES)]
INDICES = {
    option: tuple(i for i, crop in enumerate(CROPS) if option == AUTO or option == crop)
    for option in OPTIONS
}


def ranked_indices(scores, crop=AUTO):
    """Keep raw softmax scores and break ties in class_names.json order."""
    return sorted(INDICES[crop], key=scores.__getitem__, reverse=True)


def selection_text(result):
    crop = result.get('crop', AUTO)
    return AUTO if crop == AUTO else f'Manual Crop Selection · {crop}'


def percentage(score):
    if 0 < score < 1e-6:
        return f'{score * 100:.3g}%'
    return f'{score:.4%}'


def mismatch_warning(result):
    crop = result.get('crop', AUTO)
    scores = result['p']
    overall = max(range(len(scores)), key=scores.__getitem__)
    if crop != AUTO and CROPS[overall] != crop:
        return (f'Crop mismatch. You selected {crop}. The highest score across all crops '
                f'was {DISPLAY[overall]} ({percentage(scores[overall])}). '
                'Check the crop or try Auto Detect before acting on this result.')
    return ''


def uncertain_crop(result):
    """Describe uncertainty without changing the winning class or any scores."""
    if result.get('crop', AUTO) != AUTO:
        return ''
    i, scores = result['i'], result['p']
    if scores[i] >= .7:
        return ''
    other = next(j for j in ranked_indices(scores) if CROPS[j] != CROPS[i])
    return (f'Uncertain match. The crop and condition come from a single prediction '
            f'below the 70% screening threshold. The strongest match for another crop '
            f'is {DISPLAY[other]} ({percentage(scores[other])}). '
            'Try a clear photo of one whole leaf against a plain background.')


def shared_condition_note(result):
    """Explain the limit of a joint label even when its score is high."""
    i = result['i']
    if result.get('crop', AUTO) != AUTO or NAMES[i] == 'Healthy':
        return ''
    others = [CROPS[j] for j, name in enumerate(NAMES) if name == NAMES[i] and j != i]
    if not others:
        return ''
    return (f'{NAMES[i]} also appears in the {others[0].lower()} classes. '
            'The model predicts crop and condition together. Even a high score can identify '
            'the wrong crop. Check another whole leaf before acting on the result.')
