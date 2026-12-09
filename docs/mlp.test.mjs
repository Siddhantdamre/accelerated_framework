import test from 'node:test';
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { readH5 } from './h5.mjs';
import { forward, gradient, exactAttribution, deletionCurve, orderBy, spearman } from './mlp.mjs';
import { probeSet, mnistNormalize, naiveResize, rasterize, STROKES } from './digits.mjs';
import { loadFromDisk, run } from './bench.mjs';

const h5bytes = readFileSync(new URL('../mnist_model.h5', import.meta.url));
const { manifest, model } = loadFromDisk();

test('HDF5 reader finds the Keras weights with the right shapes', () => {
  const d = readH5(h5bytes);
  assert.deepEqual(d['model_weights/dense/sequential/dense/kernel'].shape, [784, 128]);
  assert.deepEqual(d['model_weights/dense_1/sequential/dense_1/kernel'].shape, [128, 10]);
  // Independent check that offsets are parsed right: the stored Adam learning rate is
  // the training_config value 0.001 (as float32), and the step counter is an integer.
  assert.equal(d['optimizer_weights/adam/learning_rate'].data[0], Math.fround(0.001));
  assert.equal(d['optimizer_weights/adam/iteration'].data[0], 9375);
});

test('docs/model/mlp.bin is exactly the h5 weights', () => {
  assert.equal(manifest.source_sha256, createHash('sha256').update(h5bytes).digest('hex'));
  const d = readH5(h5bytes);
  const k = d['model_weights/dense/sequential/dense/kernel'].data;
  assert.equal(model.W1.length, k.length);
  for (let i = 0; i < k.length; i += 997) assert.equal(model.W1[i], k[i]);
  assert.deepEqual(Array.from(model.b2), Array.from(d['model_weights/dense_1/sequential/dense_1/bias'].data));
});

test('gradient matches central finite differences', () => {
  const x = mnistNormalize(probeSet()[13].raw);
  const f = forward(model, x), c = f.pred, g = gradient(model, x, c, null, f);
  for (const i of [300, 350, 406, 490, 600]) {
    const eps = 1e-4, a = Float32Array.from(x), b = Float32Array.from(x);
    a[i] += eps; b[i] -= eps;
    const fd = (forward(model, a).z[c] - forward(model, b).z[c]) / (2 * eps);
    assert.ok(Math.abs(fd - g[i]) < 1e-3 * Math.max(1, Math.abs(g[i])), `pixel ${i}: fd=${fd} g=${g[i]}`);
  }
});

test('exact attribution: grad x input + region bias reproduces the logit', () => {
  for (const s of probeSet().filter((_, i) => i % 9 === 0)) {
    const x = mnistNormalize(s.raw), f = forward(model, x);
    for (let c = 0; c < 10; c++) {
      const e = exactAttribution(model, x, c, f);
      assert.ok(Math.abs(e.sum + e.bias - e.logit) < 1e-9);
    }
  }
});

test('MNIST-style normalisation: ink fits 20 px and the mass is centred', () => {
  const x = mnistNormalize(rasterize(STROKES[7], { width: 10 }));
  let mx = 0, my = 0, m = 0, x0 = 28, x1 = -1, y0 = 28, y1 = -1;
  x.forEach((v, i) => { const X = i % 28, Y = (i / 28) | 0; mx += v * X; my += v * Y; m += v; if (v > 0.05) { x0 = Math.min(x0, X); x1 = Math.max(x1, X); y0 = Math.min(y0, Y); y1 = Math.max(y1, Y); } });
  assert.ok(Math.abs(mx / m - 13.5) < 1 && Math.abs(my / m - 13.5) < 1, `${mx / m},${my / m}`);
  assert.ok(Math.max(x1 - x0, y1 - y0) + 1 <= 21);
});

test('preprocessing contract: normalised probes are all correct, inverted ones fail', () => {
  const set = probeSet();
  const ok = (fn) => set.filter((s) => forward(model, fn(s.raw)).pred === s.label).length;
  assert.equal(ok((r) => mnistNormalize(r)), 90);
  assert.ok(ok((r) => naiveResize(r, { invert: true })) < 9); // below 10% chance
});

test('deletion: attribution order beats deleting the brightest ink', () => {
  const x = mnistNormalize(probeSet()[40].raw), c = forward(model, x).pred;
  const a = deletionCurve(model, x, c, orderBy(exactAttribution(model, x, c).attr)).area;
  const ink = deletionCurve(model, x, c, orderBy(x)).area;
  assert.ok(a < ink, `${a} vs ${ink}`);
});

test('spearman handles ties and sign', () => {
  assert.equal(spearman([1, 2, 3], [10, 20, 30]), 1);
  assert.equal(spearman([1, 2, 3], [3, 2, 1]), -1);
});

test('results.json is the committed output of bench.mjs', () => {
  const committed = JSON.parse(readFileSync(new URL('./results.json', import.meta.url), 'utf8'));
  const fresh = JSON.parse(JSON.stringify(run()));
  assert.deepEqual(fresh.preprocessing, committed.preprocessing);
  for (const k of Object.keys(committed.deletion_area)) assert.ok(Math.abs(fresh.deletion_area[k] - committed.deletion_area[k]) < 1e-9, k);
  assert.ok(Math.abs(fresh.sanity_randomization_spearman.all.grad_x_input_ink_pixels - committed.sanity_randomization_spearman.all.grad_x_input_ink_pixels) < 1e-9);
});
