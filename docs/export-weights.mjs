#!/usr/bin/env node
// Extract the trained MLP from mnist_model.h5 into docs/model/ for the browser demo.
// Usage: node docs/export-weights.mjs
import { readFileSync, writeFileSync, mkdirSync } from 'node:fs';
import { createHash } from 'node:crypto';
import { fileURLToPath } from 'node:url';
import { dirname, join } from 'node:path';
import { readH5 } from './h5.mjs';

const here = dirname(fileURLToPath(import.meta.url));
const src = join(here, '..', 'mnist_model.h5');
const bytes = readFileSync(src);
const d = readH5(bytes);
const parts = [
  ['W1', 'model_weights/dense/sequential/dense/kernel'],
  ['b1', 'model_weights/dense/sequential/dense/bias'],
  ['W2', 'model_weights/dense_1/sequential/dense_1/kernel'],
  ['b2', 'model_weights/dense_1/sequential/dense_1/bias'],
];
const manifest = {
  source: 'mnist_model.h5', source_sha256: createHash('sha256').update(bytes).digest('hex'),
  architecture: 'Flatten(28x28) -> Dense(128, relu) -> Dense(10, softmax)',
  adam_iterations: d['optimizer_weights/adam/iteration']?.data?.[0] ?? null,
  tensors: [],
};
let offset = 0;
const chunks = [];
for (const [name, path] of parts) {
  const t = d[path];
  if (!t?.data) throw new Error(`missing ${path}`);
  manifest.tensors.push({ name, shape: t.shape, offset, length: t.data.length });
  offset += t.data.length;
  chunks.push(Buffer.from(t.data.buffer, t.data.byteOffset, t.data.byteLength));
}
mkdirSync(join(here, 'model'), { recursive: true });
writeFileSync(join(here, 'model', 'mlp.bin'), Buffer.concat(chunks));
writeFileSync(join(here, 'model', 'manifest.json'), JSON.stringify(manifest, null, 2) + '\n');
console.log(`wrote docs/model/mlp.bin (${offset} float32) and manifest.json`);
