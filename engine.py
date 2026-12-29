import io
import os
import struct

# Avoid slow oneDNN convolution paths observed on the Windows demo host.
if os.name == "nt":
    os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
# Bound CPU contention on shared hosts before importing TensorFlow.
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "2")
import time
import logging
from datetime import datetime, timezone
import numpy as np
from PIL import Image, ImageOps
from evidence import ROOT, LABELS
from crops import AUTO, ranked_indices


class InvalidImageError(ValueError):
    """A file problem the user can fix by choosing a different image."""


def _validate_upload(data):
    if not data:
        raise InvalidImageError("This file is empty. Choose a JPEG or PNG photo.")
    if len(data) > 10*1024**2:
        raise InvalidImageError("Choose an image up to 10 MB.")
    try:
        with Image.open(io.BytesIO(data), formats=['JPEG', 'PNG']) as im:
            if im.width*im.height > 16000000 or min(im.size) < 32:
                raise InvalidImageError("Use a photo at least 32 pixels per side and up to 16 megapixels.")
            if getattr(im, 'is_animated', False):
                raise InvalidImageError("Choose a still JPEG or PNG. Animated images are unsupported.")
            orientation = im.getexif().get(274, 1)
        # verify() needs a fresh PNG reader after EXIF access.
        with Image.open(io.BytesIO(data), formats=['JPEG', 'PNG']) as im:
            im.verify()
    except InvalidImageError:
        raise
    except Image.DecompressionBombError as exc:
        raise InvalidImageError("Choose a smaller photo, up to 16 megapixels.") from exc
    except (OSError, ValueError, SyntaxError, EOFError, struct.error) as exc:
        raise InvalidImageError("Choose a readable JPEG or PNG. The file may be damaged or in another format.") from exc
    return orientation


def decode(data):
    """Validate with Pillow, then decode the original bytes exactly as in cell 16."""
    orientation = _validate_upload(data)
    # Keep runtime initialization outside the file-validation error handler.
    import tensorflow as tf
    try:
        rgb = tf.io.decode_image(data, channels=3, expand_animations=False)
    except tf.errors.InvalidArgumentError as exc:
        raise InvalidImageError("Choose a readable JPEG or PNG. Try exporting the photo again.") from exc
    image = Image.fromarray(rgb.numpy())
    # Keep native pixel order for inference. Rotate the preview and CAM together.
    if orientation in range(2, 9):
        image.getexif()[274] = orientation
    return image


def preview(image, heat=None):
    """Apply display orientation without resampling the input to ResNet50."""
    if heat is not None:
        heat.getexif()[274] = image.getexif().get(274, 1)
    shown = ImageOps.exif_transpose(image if heat is None else heat)
    shown.thumbnail((720, 720))
    return shown


def model_input(image):
    import tensorflow as tf
    return (tf.image.resize(np.asarray(image), (224, 224)) / 255.)[None]


def load():
    import tensorflow as tf
    model = tf.keras.models.load_model(ROOT/'deployment_model.keras', compile=False)
    if model.input_shape[1:] != (224,224,3) or model.output_shape[-1] != len(LABELS):
        raise ValueError('Unexpected model dimensions')
    return model


def analyse(model, image, crop=AUTO):
    import tensorflow as tf
    start = time.perf_counter()
    x = model_input(image)
    features = None
    try:
        layer = model.get_layer('cam_features')
        probe = tf.keras.Model(model.input, [layer.output, model.output])
        features, prediction = probe(x, training=False)
    except (ValueError, AttributeError, KeyError):
        logging.exception("Missing spatial feature output")
        prediction = model(x, training=False)
    probs = prediction.numpy()[0]
    elapsed = time.perf_counter()-start
    if not np.all(np.isfinite(probs)) or not np.isclose(probs.sum(), 1):
        raise ValueError('Invalid output')
    # Keep the full score vector. Grad-CAM must target the same original
    # output neuron as the displayed result, even when another crop wins.
    idx = ranked_indices(probs, crop)[0]
    result = dict(p=probs.tolist(), i=idx, crop=crop, seconds=elapsed,
                  date=datetime.now(timezone.utc).strftime('%d %b %Y | %H:%M:%S UTC'))
    if features is None:
        return result, None
    heat = None
    try:
        # Replay only the inexpensive head so gradients work with a frozen backbone.
        with tf.GradientTape() as tape:
            tape.watch(features)
            y = features
            for head in model.layers[model.layers.index(layer)+1:]:
                y = head(y, training=False)
            score = y[0,idx]
        grad = tape.gradient(score, features)
        weights = tf.reduce_mean(grad, axis=(1,2), keepdims=True)
        h = tf.nn.relu(tf.reduce_sum(features*weights, axis=-1))[0].numpy()
        if np.allclose(y.numpy()[0], probs, atol=1e-5) and np.isfinite(h).all() and h.max()>0:
            heat = Image.fromarray(np.uint8(h/h.max()*255)).resize(image.size, Image.Resampling.BILINEAR)
            heat = ImageOps.colorize(heat, '#132257', '#fff576', '#ef4638')
    except Exception:
        logging.exception('Grad-CAM unavailable')
    return result, heat
