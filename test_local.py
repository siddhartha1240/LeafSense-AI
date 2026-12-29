import base64
import io
import json
import unittest
from unittest.mock import patch
import numpy as np
from PIL import Image
from evidence import results, LABELS, ROOT
from engine import InvalidImageError, decode, load, analyse, model_input, preview
from crops import AUTO, OPTIONS, DISPLAY, INDICES, NAMES, mismatch_warning, percentage, ranked_indices
from guide import GUIDE, report


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = load()
        grid = Image.open(io.BytesIO(base64.b64decode(results()[4])))
        cls.sample = grid.crop((10,26,277,292)).convert('RGB')

    def test_invalid(self):
        for data in (b'', b'bad', b'x' * (10 * 1024**2 + 1)):
            with self.subTest(size=len(data)), self.assertRaises(InvalidImageError):
                decode(data)
        for fmt in ('JPEG', 'PNG', 'GIF'):
            buf = io.BytesIO()
            self.sample.save(buf, fmt)
            data = buf.getvalue()
            with self.subTest(fmt=fmt), self.assertRaises(InvalidImageError):
                decode(data if fmt == 'GIF' else data[:len(data)//2])

    def test_image_limits(self):
        buf = io.BytesIO()
        self.sample.resize((31, 100)).save(buf, 'PNG')
        with self.assertRaisesRegex(InvalidImageError, '32 pixels'):
            decode(buf.getvalue())
        buf = io.BytesIO()
        self.sample.save(buf, 'PNG', save_all=True, append_images=[self.sample.rotate(90)])
        with self.assertRaisesRegex(InvalidImageError, 'still'):
            decode(buf.getvalue())

    def test_backend_error_is_distinct_from_a_bad_upload(self):
        buf = io.BytesIO()
        self.sample.save(buf, 'JPEG')
        with patch.dict('sys.modules', {'tensorflow': None}):
            with self.assertRaises(ModuleNotFoundError):
                decode(buf.getvalue())
            with self.assertRaises(InvalidImageError):
                decode(b'bad')

    def test_notebook_contract(self):
        import tensorflow as tf
        cells = json.loads((ROOT/'plant_disease_detection.ipynb').read_text('utf8'))['cells']
        printed = ''.join(''.join(o.get('text', [])) for o in cells[4]['outputs'])
        self.assertIn(str(LABELS), printed.splitlines())
        self.assertEqual(self.model.input_shape, (None,224,224,3))
        self.assertEqual(self.model.output_shape, (None,15))
        pre = tf.keras.Model(self.model.input, self.model.get_layer('normalization').output)
        for fmt, mode, orientation in [('JPEG','RGB',1), ('JPEG','RGB',6),
                                       ('PNG','L',1), ('PNG','RGBA',1)]:
            with self.subTest(fmt=fmt, mode=mode, orientation=orientation):
                buf = io.BytesIO()
                exif = Image.Exif()
                exif[274] = orientation
                self.sample.convert(mode).save(buf, fmt, exif=exif)
                data = buf.getvalue()
                original = tf.io.decode_image(data, channels=3, expand_animations=False)
                ref = tf.image.resize(original, (224,224)) / 255.
                image = decode(data)
                actual = model_input(image)
                np.testing.assert_array_equal(actual[0], ref)
                expected = ref.numpy()[..., ::-1] * 255. - np.float32([103.939,116.779,123.68])
                np.testing.assert_allclose(pre(actual,training=False)[0], expected, atol=1e-5)
                self.assertEqual(preview(image).size, image.size[::-1] if orientation==6 else image.size)
                self.assertEqual(preview(image, Image.new('RGB',image.size)).size, preview(image).size)

    def test_scan(self):
        counts, scores, curves, matrices, grid = results()
        self.assertEqual(sorted(counts), LABELS)
        self.assertEqual([len(x) for x in curves.values()], [8,11,11])
        self.assertEqual(len(matrices),3)
        for fmt in ['PNG','JPEG']:
            buf = io.BytesIO()
            self.sample.save(buf, fmt)
            result, heat = analyse(self.model, decode(buf.getvalue()))
            print(fmt, LABELS[result['i']], max(result['p']))
            self.assertIsNotNone(heat)
            self.assertAlmostEqual(sum(result['p']),1,places=5)
            self.assertEqual(result['crop'], AUTO)
            self.assertEqual(result['i'], np.argmax(result['p']))

    def test_crop_mapping(self):
        self.assertEqual(OPTIONS, ('Auto Detect', 'Tomato', 'Potato', 'Bell Pepper'))
        for crop, prefix, size in [(AUTO, '', 15), ('Tomato', 'Tomato_', 10),
                                   ('Potato', 'Potato___', 3), ('Bell Pepper', 'Pepper__bell___', 2)]:
            expected = tuple(i for i, label in enumerate(LABELS) if label.startswith(prefix))
            self.assertEqual(INDICES[crop], expected)
            self.assertEqual(len(expected), size)
        with self.assertRaises(KeyError):
            ranked_indices([0]*15, 'Unsupported')

    def test_crop_scans(self):
        # Independent forward pass and notebook-style gradient computation.
        import tensorflow as tf
        probe = tf.keras.Model(self.model.input, [self.model.get_layer('cam_features').output,
                                                  self.model.output])
        x = tf.image.resize(np.asarray(self.sample), (224,224))[None] / 255.
        with tf.GradientTape(persistent=True) as tape:
            tape.watch(x)
            features, prediction = probe(x, training=False)
            targets = tf.unstack(prediction[0])
        raw = prediction[0].numpy()
        for crop in OPTIONS:
            with self.subTest(crop=crop):
                result, heat = analyse(self.model, self.sample, crop)
                indices = INDICES[crop]
                ordered = sorted(indices, key=lambda j: -raw[j])
                i = ordered[0]
                self.assertEqual(result['crop'], crop)
                self.assertEqual(result['i'], i)
                np.testing.assert_allclose(result['p'], raw, rtol=1e-5, atol=0)
                self.assertEqual(ranked_indices(result['p'], crop), ordered)
                conflict = int(raw.argmax()) not in indices
                self.assertEqual(bool(mismatch_warning(result)), conflict)
                html = report(result).decode()
                self.assertIn(crop, html)
                self.assertEqual('Manual Crop Selection' in html, crop != AUTO)
                self.assertEqual('Crop mismatch.' in html, conflict)
                self.assertEqual('Low confidence' in html, raw[i] < .7)
                self.assertIn(GUIDE[NAMES[i]][-1], html)
                rows = html.split('<section>')[1].split('</section>')[0]
                self.assertEqual(rows.count('<strong>'), min(len(indices),3))
                for j in ordered[:3]:
                    self.assertIn(f'{DISPLAY[j]} <strong>{percentage(raw[j].item())}</strong>', rows)

                grad = tape.gradient(targets[i], features)
                weights = tf.reduce_mean(grad, axis=(1,2), keepdims=True)
                expected = tf.nn.relu(tf.reduce_sum(features*weights, axis=-1))[0].numpy()
                if expected.max() == 0:
                    self.assertIsNone(heat)
                else:
                    from PIL import ImageOps
                    pixels = Image.fromarray(np.uint8(expected/expected.max()*255))
                    pixels = pixels.resize(self.sample.size, Image.Resampling.BILINEAR)
                    reference = ImageOps.colorize(pixels, '#132257', '#fff576', '#ef4638')
                    np.testing.assert_allclose(np.asarray(heat), np.asarray(reference), atol=2)
        del tape


if __name__ == '__main__':
    unittest.main()
