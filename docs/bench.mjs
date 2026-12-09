#!/usr/bin/env node
// Probe the repo's trained MLP (mnist_model.h5) and test its explanations.
// Writes docs/results.json. Usage: node docs/bench.mjs
import { readFileSync, writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';
import { loadModel, forward, exactAttribution, integratedGradients, gradient, randomized, spearman, deletionCurve, orderBy, rng } from './mlp.mjs';
import { probeSet, mnistNormalize, naiveResize } from './digits.mjs';

const here = dirname(fileURLToPath(import.meta.url));
export function loadFromDisk() {
  const manifest = JSON.parse(readFileSync(join(here, 'model', 'manifest.json'), 'utf8'));
  const b = readFileSync(join(here, 'model', 'mlp.bin'));
  return { manifest, model: loadModel(manifest, new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.length))) };
}

const mean = (xs) => xs.reduce((a, b) => a + b, 0) / xs.length;

export function run() {
  const { manifest, model } = loadFromDisk();
  const set = probeSet();

  // 1. Preprocessing contract.
  const acc = (fn) => set.filter((s) => forward(model, fn(s.raw)).pred === s.label).length;
  const preprocessing = {
    n: set.length,
    mnist_normalized: acc((r) => mnistNormalize(r)),
    plain_resize: acc((r) => naiveResize(r)),
    plain_resize_inverted: acc((r) => naiveResize(r, { invert: true })),
  };

  // 2-4 run on the correctly normalised inputs, explaining the predicted class.
  const xs = set.map((s) => mnistNormalize(s.raw));
  let maxCompletenessErr = 0;
  const igGap = [];
  const sanity = { top: { gxi: [], gxiInk: [], grad: [] }, all: { gxi: [], gxiInk: [], grad: [] } };
  const inputCorr = [];
  const del = { gradXInput: [], integratedGradients: [], inkIntensity: [], random: [] };
  const rand = { top: randomized(model, 'top', 7), all: randomized(model, 'all', 7) };
  const r = rng(11);
  xs.forEach((x, n) => {
    const f = forward(model, x), c = f.pred;
    const e = exactAttribution(model, x, c, f);
    maxCompletenessErr = Math.max(maxCompletenessErr, Math.abs(e.sum + e.bias - e.logit));
    const ig = integratedGradients(model, x, c, 64);
    const igSum = ig.reduce((a, b) => a + b, 0);
    const z0 = forward(model, new Float32Array(784)).z[c];
    igGap.push(Math.abs(igSum - (e.logit - z0)));

    const ink = Array.from(x, (v, i) => i).filter((i) => x[i] > 0);
    const absAttr = e.attr.map(Math.abs);
    inputCorr.push(spearman(absAttr, x));
    const g = gradient(model, x, c, null, f);
    for (const which of ['top', 'all']) {
      const rm = rand[which];
      const rc = forward(rm, x).pred;
      const ra = exactAttribution(rm, x, rc).attr.map(Math.abs);
      sanity[which].gxi.push(spearman(absAttr, ra));
      sanity[which].gxiInk.push(spearman(ink.map((i) => absAttr[i]), ink.map((i) => ra[i])));
      sanity[which].grad.push(spearman(g.map(Math.abs), gradient(rm, x, rc).map(Math.abs)));
    }

    const shuffled = ink.slice();
    for (let i = shuffled.length - 1; i > 0; i--) { const j = Math.floor(r() * (i + 1)); [shuffled[i], shuffled[j]] = [shuffled[j], shuffled[i]]; }
    del.gradXInput.push(deletionCurve(model, x, c, orderBy(e.attr)).area);
    del.integratedGradients.push(deletionCurve(model, x, c, orderBy(ig)).area);
    del.inkIntensity.push(deletionCurve(model, x, c, orderBy(x)).area);
    del.random.push(deletionCurve(model, x, c, shuffled).area);
  });

  return {
    generated_by: 'node docs/bench.mjs',
    model: { source_sha256: manifest.source_sha256, architecture: manifest.architecture, adam_iterations: manifest.adam_iterations },
    probe_set: '90 procedural stroke digits (10 digits x 3 widths x 3 slants), docs/digits.mjs; not MNIST',
    preprocessing,
    completeness: { max_abs_error: maxCompletenessErr, note: 'sum_i x_i*grad_i + region bias == logit' },
    integrated_gradients_completeness_gap: { mean: mean(igGap), max: Math.max(...igGap), steps: 64 },
    sanity_randomization_spearman: Object.fromEntries(Object.entries(sanity).map(([k, v]) => [k, {
      grad_x_input_all_pixels: mean(v.gxi), grad_x_input_ink_pixels: mean(v.gxiInk), gradient_all_pixels: mean(v.grad) }])),
    grad_x_input_vs_input_spearman: mean(inputCorr),
    deletion_area: Object.fromEntries(Object.entries(del).map(([k, v]) => [k, mean(v)])),
  };
}

if (process.argv[1] && fileURLToPath(import.meta.url) === process.argv[1]) {
  const res = run();
  writeFileSync(join(here, 'results.json'), JSON.stringify(res, null, 2) + '\n');
  console.log(JSON.stringify(res, null, 2));
}
