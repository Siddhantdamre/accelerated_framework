// The repository's trained MNIST MLP, re-implemented exactly in dependency-free JS,
// with attributions that are exact for a ReLU network and checks that test them.

export function loadModel(manifest, f32) {
  const t = {};
  for (const { name, shape, offset, length } of manifest.tensors) t[name] = { shape, data: f32.subarray(offset, offset + length) };
  return { W1: t.W1.data, b1: t.b1.data, W2: t.W2.data, b2: t.b2.data, H: t.b1.shape[0], C: t.b2.shape[0], D: t.W1.shape[0] };
}

// Forward pass. x: Float32Array(784) in [0,1], white ink on black (MNIST convention).
export function forward(m, x) {
  const { W1, b1, W2, b2, H, C, D } = m;
  const pre = new Float64Array(H);
  for (let j = 0; j < H; j++) pre[j] = b1[j];
  for (let i = 0; i < D; i++) { const xi = x[i]; if (xi === 0) continue; const row = i * H; for (let j = 0; j < H; j++) pre[j] += xi * W1[row + j]; }
  const h = pre.map((v) => (v > 0 ? v : 0));
  const z = new Float64Array(C);
  for (let c = 0; c < C; c++) z[c] = b2[c];
  for (let j = 0; j < H; j++) { if (!h[j]) continue; const row = j * C; for (let c = 0; c < C; c++) z[c] += h[j] * W2[row + c]; }
  const mx = Math.max(...z);
  const e = z.map((v) => Math.exp(v - mx));
  const s = e.reduce((a, b) => a + b, 0);
  return { pre, h, z, p: e.map((v) => v / s), pred: z.indexOf(mx) };
}

// d z_c / d x for the current ReLU activation pattern; optionally of z_c - z_k (contrastive).
export function gradient(m, x, c, k = null, fwd = forward(m, x)) {
  const { W1, W2, H, C, D } = m;
  const v = new Float64Array(H);
  for (let j = 0; j < H; j++) if (fwd.pre[j] > 0) v[j] = W2[j * C + c] - (k === null ? 0 : W2[j * C + k]);
  const g = new Float64Array(D);
  for (let i = 0; i < D; i++) { let s = 0; const row = i * H; for (let j = 0; j < H; j++) s += W1[row + j] * v[j]; g[i] = s; }
  return g;
}

// A ReLU MLP is linear inside each activation region, so
//   z_c(x) = sum_i x_i * g_i(x) + bias_c(x)      EXACTLY,
// where bias_c(x) = b2_c + sum_{active j} b1_j W2_jc. Gradient x input is therefore a
// complete decomposition of the logit (no path integral needed), with the region's
// effective bias as the remainder. This replaces "Grad-CAM", which needs spatial conv
// feature maps that this Dense-only model does not have.
export function exactAttribution(m, x, c, fwd = forward(m, x)) {
  const g = gradient(m, x, c, null, fwd);
  const attr = new Float64Array(x.length);
  let sum = 0;
  for (let i = 0; i < x.length; i++) { attr[i] = x[i] * g[i]; sum += attr[i]; }
  let bias = m.b2[c];
  for (let j = 0; j < m.H; j++) if (fwd.pre[j] > 0) bias += m.b1[j] * m.W2[j * m.C + c];
  return { attr, sum, bias, logit: fwd.z[c] };
}

// Integrated Gradients from a black baseline (Sundararajan et al., 2017), midpoint rule.
export function integratedGradients(m, x, c, steps = 64) {
  const total = new Float64Array(x.length);
  const xs = new Float32Array(x.length);
  for (let s = 0; s < steps; s++) {
    const a = (s + 0.5) / steps;
    for (let i = 0; i < x.length; i++) xs[i] = a * x[i];
    const g = gradient(m, xs, c);
    for (let i = 0; i < x.length; i++) total[i] += g[i];
  }
  return total.map((v, i) => (v / steps) * x[i]);
}

// ---------- checks on explanations ----------
export function rng(seed) {
  let a = seed >>> 0;
  return () => { a = (a + 0x6d2b79f5) | 0; let t = Math.imul(a ^ (a >>> 15), 1 | a); t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t; return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}

// Cascading randomisation (Adebayo et al., 2018): re-initialise layers from the top,
// Glorot-uniform like Keras' default. 'top' = output layer only, 'all' = both layers.
export function randomized(m, which, seed = 1) {
  const r = rng(seed);
  const glorot = (n, fanIn, fanOut) => { const lim = Math.sqrt(6 / (fanIn + fanOut)); return Float32Array.from({ length: n }, () => (2 * r() - 1) * lim); };
  const out = { ...m };
  out.W2 = glorot(m.W2.length, m.H, m.C); out.b2 = new Float32Array(m.C);
  if (which === 'all') { out.W1 = glorot(m.W1.length, m.D, m.H); out.b1 = new Float32Array(m.H); }
  return out;
}

export function spearman(a, b) {
  const rank = (v) => {
    const idx = Array.from(v, (_, i) => i).sort((i, j) => v[i] - v[j]);
    const r = new Float64Array(v.length);
    for (let i = 0; i < idx.length;) { let j = i; while (j < idx.length && v[idx[j]] === v[idx[i]]) j++; for (let k = i; k < j; k++) r[idx[k]] = (i + j - 1) / 2; i = j; }
    return r;
  };
  const ra = rank(a), rb = rank(b), n = a.length;
  const ma = ra.reduce((s, v) => s + v, 0) / n, mb = rb.reduce((s, v) => s + v, 0) / n;
  let num = 0, da = 0, db = 0;
  for (let i = 0; i < n; i++) { num += (ra[i] - ma) * (rb[i] - mb); da += (ra[i] - ma) ** 2; db += (rb[i] - mb) ** 2; }
  return num / Math.sqrt(da * db);
}

// Deletion test: zero pixels in the given order (most important first), 20 steps over the
// ink pixels, and record the normalised logit of the originally predicted class.
// Lower area = the ordering found pixels the model actually relies on.
export function deletionCurve(m, x, c, order, steps = 20) {
  const ink = order.filter((i) => x[i] > 0);
  const z0 = forward(m, x).z[c];
  const xs = Float32Array.from(x);
  const curve = [1];
  for (let s = 1; s <= steps; s++) {
    const upto = Math.round((s / steps) * ink.length);
    for (let k = Math.round(((s - 1) / steps) * ink.length); k < upto; k++) xs[ink[k]] = 0;
    curve.push(forward(m, xs).z[c] / Math.abs(z0 || 1));
  }
  const area = curve.reduce((a, v, i) => a + (i ? (v + curve[i - 1]) / 2 : 0), 0) / steps;
  return { curve, area };
}

export const orderBy = (scores) => Array.from(scores, (_, i) => i).sort((i, j) => scores[j] - scores[i]);
