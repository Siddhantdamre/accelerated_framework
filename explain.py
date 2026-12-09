"""Preprocessing and exact attributions for the Dense-only MNIST model.

Grad-CAM needs spatial feature maps from a convolutional layer. This model is
Flatten -> Dense(128, relu) -> Dense(10, softmax), so Grad-CAM is undefined for it
(grad_cam.py remains for CNN models). For a ReLU network, gradient x input plus the
activation region's effective bias equals the logit exactly, so it is a complete
explanation. The JS twin in docs/mlp.mjs is tested against this identity.
"""
import numpy as np
import tensorflow as tf
from PIL import Image


def to_mnist(image: Image.Image) -> np.ndarray:
    """Convert an uploaded picture to the MNIST input convention.

    White ink on black, digit scaled so its longer side is 20 px, centre of mass at the
    centre of a 28x28 frame, values in [0, 1]. Dark-on-light photos are inverted.
    """
    a = np.asarray(image.convert("L"), dtype=np.float32) / 255.0
    if a.mean() > 0.5:  # typical photo or scan: dark ink on white paper
        a = 1.0 - a
    ys, xs = np.nonzero(a > 0.05)
    out = np.zeros((28, 28), dtype=np.float32)
    if len(xs) == 0:
        return out
    crop = a[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    h, w = crop.shape
    scale = 20.0 / max(h, w)
    tw, th = max(1, round(w * scale)), max(1, round(h * scale))
    small = np.asarray(Image.fromarray((crop * 255).astype(np.uint8)).resize((tw, th), Image.BOX), dtype=np.float32) / 255.0
    mass = small.sum()
    cy, cx = (np.indices(small.shape) * small).reshape(2, -1).sum(axis=1) / mass
    oy, ox = int(round(14 - cy - 0.5)), int(round(14 - cx - 0.5))
    for y in range(th):
        for x in range(tw):
            Y, X = y + oy, x + ox
            if 0 <= Y < 28 and 0 <= X < 28:
                out[Y, X] = small[y, x]
    return out


def explain_image(model, image: np.ndarray, target=None):
    """Return (class, attribution[28x28], logit, region_bias) for one 28x28 image."""
    x = tf.convert_to_tensor(image[None, ...], dtype=tf.float32)
    hidden, out = model.get_layer("dense"), model.get_layer("dense_1")
    with tf.GradientTape() as tape:
        tape.watch(x)
        pre = tf.matmul(tf.reshape(x, (1, -1)), hidden.kernel) + hidden.bias
        logits = tf.matmul(tf.nn.relu(pre), out.kernel) + out.bias
        c = int(tf.argmax(logits[0])) if target is None else int(target)
        z = logits[0, c]
    grad = tape.gradient(z, x)[0].numpy()
    attribution = grad * image
    active = (pre.numpy()[0] > 0).astype(np.float32)
    region_bias = float(out.bias.numpy()[c] + (hidden.bias.numpy() * active) @ out.kernel.numpy()[:, c])
    return c, attribution, float(z), region_bias
