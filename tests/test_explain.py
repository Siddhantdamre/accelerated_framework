"""Checks explain.py against the committed model. Runs in CI (needs tensorflow, pillow)."""
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tensorflow.keras.models import load_model  # noqa: E402

from explain import explain_image, to_mnist  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL = load_model(os.path.join(ROOT, "mnist_model.h5"))


def drawn_one(dark_on_light):
    img = Image.new("L", (200, 200), 255 if dark_on_light else 0)
    ImageDraw.Draw(img).line([(100, 30), (100, 170)], fill=0 if dark_on_light else 255, width=18)
    return img


def test_completeness_matches_logit():
    x = to_mnist(drawn_one(False))
    for target in range(10):
        c, attr, logit, bias = explain_image(MODEL, x, target)
        assert c == target
        assert abs(attr.sum() + bias - logit) < 1e-3


def test_logits_agree_with_keras_softmax():
    x = to_mnist(drawn_one(False))
    probs = MODEL.predict(x[None, ...], verbose=0)[0]
    c, _, _, _ = explain_image(MODEL, x)
    assert c == int(np.argmax(probs))


def test_to_mnist_inverts_photos_and_centres():
    a, b = to_mnist(drawn_one(True)), to_mnist(drawn_one(False))
    assert np.allclose(a, b, atol=0.05)
    ys, xs = np.nonzero(a > 0.05)
    assert ys.max() - ys.min() + 1 <= 21
    cy = (np.indices(a.shape)[0] * a).sum() / a.sum()
    assert abs(cy - 13.5) < 1.0
