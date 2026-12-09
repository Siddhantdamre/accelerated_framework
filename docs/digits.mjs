// Procedural "stroke digits": each digit is a few polylines/arcs in a unit box, rendered
// as anti-aliased strokes and normalised the way MNIST was built (fit to a 20x20 box,
// then centred by centre of mass in 28x28). They are NOT MNIST samples; they are a small,
// reproducible, key-free probe set written for this repo.

const arc = (cx, cy, rx, ry, a0, a1, n = 16) => Array.from({ length: n + 1 }, (_, k) => {
  const a = a0 + ((a1 - a0) * k) / n;
  return [cx + rx * Math.cos(a), cy + ry * Math.sin(a)];
});
const P = Math.PI;
// Coordinates: x right, y down, digit roughly in [0.2,0.8] x [0.1,0.9].
export const STROKES = {
  0: [arc(0.5, 0.5, 0.24, 0.38, 0, 2 * P, 32)],
  1: [[[0.42, 0.22], [0.54, 0.1], [0.54, 0.9]]],
  2: [arc(0.5, 0.32, 0.24, 0.2, P * 1.05, P * 2.25).concat([[0.26, 0.9], [0.78, 0.9]])],
  3: [arc(0.48, 0.3, 0.22, 0.19, P * 1.1, P * 2.5), arc(0.48, 0.69, 0.25, 0.21, P * 1.5, P * 2.9)],
  4: [[[0.62, 0.9], [0.62, 0.1], [0.22, 0.64], [0.8, 0.64]]],
  5: [[[0.74, 0.1], [0.32, 0.1], [0.29, 0.46]], arc(0.5, 0.65, 0.25, 0.24, P * 1.2, P * 2.85)],
  6: [arc(0.5, 0.67, 0.23, 0.22, 0, 2 * P, 28), [[0.27, 0.66], [0.36, 0.33], [0.62, 0.1]]],
  7: [[[0.24, 0.12], [0.78, 0.12], [0.42, 0.9]]],
  8: [arc(0.5, 0.29, 0.19, 0.18, 0, 2 * P, 28), arc(0.5, 0.69, 0.24, 0.21, 0, 2 * P, 28)],
  9: [arc(0.5, 0.33, 0.22, 0.22, 0, 2 * P, 28), [[0.72, 0.36], [0.66, 0.66], [0.46, 0.9]]],
};

function distToSeg(px, py, [ax, ay], [bx, by]) {
  const dx = bx - ax, dy = by - ay;
  const t = Math.max(0, Math.min(1, ((px - ax) * dx + (py - ay) * dy) / (dx * dx + dy * dy || 1)));
  return Math.hypot(px - ax - t * dx, py - ay - t * dy);
}

// Render strokes on a hi-res canvas (side S), with slant and stroke width in canvas px.
export function rasterize(strokes, { S = 112, width = 9, slant = 0 } = {}) {
  const img = new Float64Array(S * S);
  const pts = strokes.map((line) => line.map(([x, y]) => [(x + slant * (0.5 - y)) * S, y * S]));
  for (let py = 0; py < S; py++) for (let px = 0; px < S; px++) {
    let d = Infinity;
    for (const line of pts) for (let k = 1; k < line.length; k++) d = Math.min(d, distToSeg(px + 0.5, py + 0.5, line[k - 1], line[k]));
    img[py * S + px] = Math.max(0, Math.min(1, width / 2 + 0.5 - d));
  }
  return { img, S };
}

// MNIST-style normalisation of any grayscale image (white ink on black, values in [0,1]):
// crop to the ink bounding box, scale so the longer side is 20 px (area averaging), paste
// into 28x28 so the centre of mass sits at (14,14).
export function mnistNormalize({ img, S, W = S, H = S }) {
  let x0 = W, y0 = H, x1 = -1, y1 = -1;
  for (let y = 0; y < H; y++) for (let x = 0; x < W; x++) if (img[y * W + x] > 0.05) { x0 = Math.min(x0, x); x1 = Math.max(x1, x); y0 = Math.min(y0, y); y1 = Math.max(y1, y); }
  const out = new Float32Array(784);
  if (x1 < 0) return out;
  const bw = x1 - x0 + 1, bh = y1 - y0 + 1, scale = 20 / Math.max(bw, bh);
  const tw = Math.max(1, Math.round(bw * scale)), th = Math.max(1, Math.round(bh * scale));
  const small = new Float64Array(tw * th);
  for (let ty = 0; ty < th; ty++) for (let tx = 0; tx < tw; tx++) {
    const sx0 = x0 + tx / scale, sx1 = x0 + (tx + 1) / scale, sy0 = y0 + ty / scale, sy1 = y0 + (ty + 1) / scale;
    let acc = 0, n = 0;
    for (let y = Math.floor(sy0); y < Math.ceil(sy1); y++) for (let x = Math.floor(sx0); x < Math.ceil(sx1); x++) {
      if (x < 0 || y < 0 || x >= W || y >= H) continue;
      acc += img[y * W + x]; n++;
    }
    small[ty * tw + tx] = n ? acc / n : 0;
  }
  let mx = 0, my = 0, mass = 0;
  for (let y = 0; y < th; y++) for (let x = 0; x < tw; x++) { const v = small[y * tw + x]; mx += v * x; my += v * y; mass += v; }
  const ox = Math.round(14 - (mass ? mx / mass : tw / 2) - 0.5), oy = Math.round(14 - (mass ? my / mass : th / 2) - 0.5);
  for (let y = 0; y < th; y++) for (let x = 0; x < tw; x++) {
    const X = x + ox, Y = y + oy;
    if (X >= 0 && Y >= 0 && X < 28 && Y < 28) out[Y * 28 + X] = Math.min(1, small[y * tw + x]);
  }
  return out;
}

// What the repo's /gradcam endpoint does: PIL convert('L').resize((28,28)) / 255 of the
// uploaded picture, no cropping or centring. For a typical upload (dark ink on white
// paper) the result is the INVERSE of the MNIST convention.
export function naiveResize({ img, S }, { invert = false } = {}) {
  const out = new Float32Array(784), f = S / 28;
  for (let y = 0; y < 28; y++) for (let x = 0; x < 28; x++) {
    let acc = 0;
    for (let yy = 0; yy < f; yy++) for (let xx = 0; xx < f; xx++) acc += img[(y * f + yy) * S + x * f + xx];
    const v = acc / (f * f);
    out[y * 28 + x] = invert ? 1 - v : v;
  }
  return out;
}

// The probe set: 10 digits x 3 stroke widths x 3 slants = 90 images.
export function probeSet() {
  const set = [];
  for (let d = 0; d <= 9; d++) for (const width of [7, 10, 13]) for (const slant of [-0.18, 0, 0.18]) {
    const raw = rasterize(STROKES[d], { width, slant });
    set.push({ label: d, width, slant, raw });
  }
  return set;
}
