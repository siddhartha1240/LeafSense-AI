from crops import (AUTO, DISPLAY, NAMES, mismatch_warning, percentage,
                   ranked_indices, selection_text, uncertain_crop, shared_condition_note)

FIELDS = ['Look for','Possible cause','Prevention','Next steps']
GUIDE = {
'Healthy': ('Even foliage without obvious spots or distortion.', 'The photo resembles healthy examples. Hidden stress may still be present.', 'Allow airflow and water consistently at soil level.', 'Inspect new growth and leaf undersides regularly.'),
'Bacterial spot': ('Small dark, sometimes water-soaked spots and scabby fruit marks.', 'Xanthomonas bacteria can spread through splashing water.', 'Start with clean transplants and avoid handling wet plants.', 'Inspect nearby plants, clean tools and seek confirmation before treatment.'),
'Early blight': ('Brown target-like rings, often on older yellowing leaves.', 'Alternaria fungi associated with crop residue.', 'Rotate away from related crops and mulch to reduce splash.', 'Remove affected foliage when dry and monitor upward spread.'),
'Late blight': ('Rapidly expanding wet-looking dark patches with possible white growth underneath.', 'Phytophthora infestans, a water mold favored by cool, humid weather.', 'Use clean planting stock and remove volunteer potatoes.', 'Avoid moving suspect material and contact local extension promptly.'),
'Leaf mold': ('Pale yellow areas above olive, velvety growth on leaf undersides.', 'Passalora fulva thrives in humid, crowded canopies.', 'Ventilate protected growing areas and space plants well.', 'Reduce condensation and remove affected debris.'),
'Septoria leaf spot': ('Many small round spots with pale centers and dark rims, often low on the plant.', 'Septoria lycopersici can spread in rain splash.', 'Stake plants and keep foliage off soil.', 'Remove heavily affected lower leaves and clean tools between plants.'),
'Two-spotted spider mite': ('Fine pale stippling, bronzing or delicate webbing.', 'Tiny sap-feeding mites often increase in hot, dry conditions.', 'Reduce dust and avoid water stress.', 'Check undersides with a lens and discuss biological controls with a local adviser.'),
'Target spot': ('Enlarging brown lesions with faint concentric bands, sometimes on fruit.', 'Corynespora cassiicola favors prolonged leaf wetness.', 'Improve airflow and limit overhead watering.', 'Check fruit and lower leaves and confirm the cause since early blight looks similar.'),
'Yellow leaf curl virus': ('Small upward-curled leaves, yellow margins and stunted shoots.', 'A virus transmitted by whiteflies.', 'Use resistant varieties where available and screen seedlings.', 'Check for whiteflies and consult extension about managing infected plants.'),
'Mosaic virus': ('Mottled light and dark green patches with distorted leaves.', 'Tomato mosaic virus can travel on contaminated hands or tools.', 'Choose tested seed and clean equipment.', 'Handle suspect plants last and request testing to distinguish similar viruses.')
}
assert set(NAMES) == set(GUIDE)


def report(r):
    i = r['i']
    crop = r.get('crop', AUTO)
    top = ranked_indices(r['p'], crop)[:3]
    rows = ''.join(f'<p>{DISPLAY[j]} <strong>{percentage(r["p"][j])}</strong></p>' for j in top)
    advice = ''.join(f'<h3>{k}</h3>{v}' for k,v in zip(FIELDS, GUIDE[NAMES[i]]))
    warnings = [mismatch_warning(r), shared_condition_note(r)]
    if r['p'][i] < .7:
        warnings.append('Low confidence · ' + (uncertain_crop(r) or 'Retake the photo in even light.'))
    warning = ''.join(f'<p class="warning">{w}</p>' for w in warnings if w)
    scope = 'All crops' if crop == AUTO else crop
    return f"""<!doctype html><html lang=en><meta charset=utf-8><meta name=viewport content="width=device-width,initial-scale=1">
<title>LeafSense AI | {DISPLAY[i]}</title><style>
body{{max-width:660px;margin:5% auto;padding:24px;font:16px/1.5 system-ui;color:#113a2c}}
header{{border-top:6px solid #168656;padding:20px 0}}section{{background:#edf6e7;padding:16px;border-radius:16px}}
.warning{{background:#fff4d9;color:#754219;border-radius:10px;padding:12px}}
strong{{float:right}}h3{{color:#127452;margin-bottom:4px}}footer{{border-top:1px solid #adc6b6;margin-top:24px;padding-top:14px}}
</style><header>LeafSense AI &nbsp; / &nbsp; Plant screening report<br>{r['date']} · ResNet50 · {r['seconds']:.3f} s</header>
<b>{selection_text(r)}</b><h1>{DISPLAY[i]}</h1>{warning}
<section><b>{scope} · Top {len(top)} matches</b>{rows}
<small>Original model scores across 15 classes. Filtering preserves each score.</small></section>{advice}
<footer>Only tomato, potato and bell pepper are supported. Unrelated images can receive high scores.
Confidence is uncalibrated. Confirm with an agricultural specialist before treatment.<br>P Siddhartha · LeafSense AI</footer></html>""".encode()
