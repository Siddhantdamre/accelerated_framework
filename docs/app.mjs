import { loadModel, forward, exactAttribution, gradient } from './mlp.mjs';
import { probeSet, mnistNormalize, naiveResize, rasterize, STROKES } from './digits.mjs';

const $ = (id) => document.getElementById(id);
const pad = $('pad'), pctx = pad.getContext('2d');
const S = 112; // analysis resolution; the 280 px pad is downsampled to it
let model;

function clearPad() { pctx.fillStyle = '#000'; pctx.fillRect(0, 0, 280, 280); }

function padImage() {
  const tmp = document.createElement('canvas'); tmp.width = S; tmp.height = S;
  const t = tmp.getContext('2d'); t.imageSmoothingEnabled = true; t.drawImage(pad, 0, 0, S, S);
  const d = t.getImageData(0, 0, S, S).data;
  const img = new Float64Array(S * S);
  for (let i = 0; i < S * S; i++) img[i] = d[4 * i] / 255;
  return { img, S };
}

function drawGray(canvas, x) {
  const c = canvas.getContext('2d'), im = c.createImageData(28, 28);
  for (let i = 0; i < 784; i++) { const v = Math.round(255 * x[i]); im.data.set([v, v, v, 255], 4 * i); }
  blit(canvas, im);
}
function drawDiverging(canvas, a) {
  const c = canvas.getContext('2d'), im = c.createImageData(28, 28);
  const m = Math.max(1e-9, ...Array.from(a, Math.abs));
  for (let i = 0; i < 784; i++) {
    const t = a[i] / m;
    const rgb = t >= 0 ? [255, Math.round(255 * (1 - t)), Math.round(255 * (1 - t))] : [Math.round(255 * (1 + t)), Math.round(255 * (1 + t)), 255];
    im.data.set([...rgb, 255], 4 * i);
  }
  blit(canvas, im);
}
function blit(canvas, im) {
  const tmp = document.createElement('canvas'); tmp.width = 28; tmp.height = 28; tmp.getContext('2d').putImageData(im, 0, 0);
  const c = canvas.getContext('2d'); c.imageSmoothingEnabled = false; c.drawImage(tmp, 0, 0, canvas.width, canvas.height);
}

function update() {
  if (!model) return;
  const raw = padImage();
  const prep = $('prep').value;
  if (!raw.img.some((v) => v > 0.05)) {
    $('bars').innerHTML = '<p class="note">Draw a digit (white on black).</p>';
    $('complete').textContent = '';
    for (const id of ['input', 'evidence', 'contrast']) $(id).getContext('2d').clearRect(0, 0, 168, 168);
    return;
  }
  const x = prep === 'mnist' ? mnistNormalize(raw) : naiveResize(raw, { invert: prep === 'inverted' });
  drawGray($('input'), x);
  const f = forward(model, x);
  const ranked = Array.from(f.p, (p, k) => [p, k]).sort((a, b) => b[0] - a[0]);
  $('bars').innerHTML = ranked.slice(0, 5).map(([p, k]) => `<div class="bar"><b>${k}</b><div style="width:${Math.max(1, 100 * p)}%"></div><span>${(100 * p).toFixed(1)}%</span></div>`).join('');
  const c = f.pred, k = ranked[1][1];
  const e = exactAttribution(model, x, c, f);
  drawDiverging($('evidence'), e.attr);
  drawDiverging($('contrast'), gradient(model, x, c, k, f));
  $('evcap').textContent = `Evidence for "${c}": gradient × input (red = for, blue = against)`;
  $('cocap').textContent = `Why "${c}" and not "${k}": ∂(z${c} − z${k})/∂x over every pixel. Blue = adding ink there moves toward "${k}".`;
  $('complete').innerHTML = `Completeness for class ${c}: Σ attributions <code>${e.sum.toFixed(6)}</code> + region bias <code>${e.bias.toFixed(6)}</code>
    = <code>${(e.sum + e.bias).toFixed(6)}</code>; logit <code>${e.logit.toFixed(6)}</code>; error <code>${Math.abs(e.sum + e.bias - e.logit).toExponential(1)}</code>.`
    + (prep !== 'mnist' ? ' <span class="warn">This is the API\'s preprocessing. Compare with the MNIST-style option.</span>' : '');
}

function loadProbe(d) {
  const { img } = rasterize(STROKES[d], { S: 280, width: 25 });
  const im = pctx.createImageData(280, 280);
  for (let i = 0; i < 280 * 280; i++) { const v = Math.round(255 * img[i]); im.data.set([v, v, v, 255], 4 * i); }
  pctx.putImageData(im, 0, 0);
  update();
}

let drawing = false, last = null;
const pos = (e) => { const r = pad.getBoundingClientRect(); return [(e.clientX - r.left) * 280 / r.width, (e.clientY - r.top) * 280 / r.height]; };
pad.addEventListener('pointerdown', (e) => { drawing = true; last = pos(e); pad.setPointerCapture(e.pointerId); });
pad.addEventListener('pointermove', (e) => {
  if (!drawing) return;
  const p = pos(e);
  pctx.strokeStyle = '#fff'; pctx.lineWidth = 22; pctx.lineCap = 'round';
  pctx.beginPath(); pctx.moveTo(...last); pctx.lineTo(...p); pctx.stroke();
  last = p; update();
});
pad.addEventListener('pointerup', () => { drawing = false; update(); });
$('clear').addEventListener('click', () => { clearPad(); update(); });
$('prep').addEventListener('change', update);
for (let d = 0; d <= 9; d++) $('probe').insertAdjacentHTML('beforeend', `<option value="${d}">${d}</option>`);
$('probe').addEventListener('change', (e) => { if (e.target.value !== '') loadProbe(Number(e.target.value)); });

async function init() {
  clearPad();
  const manifest = await (await fetch('model/manifest.json')).json();
  const bin = await (await fetch('model/mlp.bin')).arrayBuffer();
  model = loadModel(manifest, new Float32Array(bin));
  loadProbe(3);
  try {
    const r = await (await fetch('results.json')).json();
    const p = r.preprocessing, s = r.sanity_randomization_spearman, d = r.deletion_area;
    $('committed').innerHTML = `
      <table>
        <tr><th>check</th><th>result</th></tr>
        <tr><td>Correct on probes: MNIST-style / plain resize / inverted</td><td class="num">${p.mnist_normalized} / ${p.plain_resize} / <span class="warn">${p.plain_resize_inverted}</span> of ${p.n}</td></tr>
        <tr><td>Exact completeness, max |Σ attr + bias − logit|</td><td class="num">${r.completeness.max_abs_error.toExponential(1)}</td></tr>
        <tr><td>Integrated Gradients (64 steps), max completeness gap</td><td class="num">${r.integrated_gradients_completeness_gap.max.toFixed(3)}</td></tr>
        <tr><td>Deletion area, lower is better: grad×input / IG / brightest ink / random</td><td class="num">${d.gradXInput.toFixed(2)} / ${d.integratedGradients.toFixed(2)} / ${d.inkIntensity.toFixed(2)} / ${d.random.toFixed(2)}</td></tr>
        <tr><td>Rank similarity to a <b>randomly initialised</b> network's map, all 784 pixels</td><td class="num warn">${s.all.grad_x_input_all_pixels.toFixed(2)}</td></tr>
        <tr><td>… on ink pixels only</td><td class="num">${s.all.grad_x_input_ink_pixels.toFixed(2)}</td></tr>
        <tr><td>… raw gradient instead of gradient × input</td><td class="num">${s.all.gradient_all_pixels.toFixed(2)}</td></tr>
      </table>
      <p class="note">On MNIST, gradient × input is zero on every background pixel for <i>any</i> network, so an all-pixel similarity
      score cannot tell a trained model from a random one. On ink pixels alone the rank correlation with the random network is still ${s.all.grad_x_input_ink_pixels.toFixed(2)},
      so a substantial part of the map's ordering reflects the input pattern rather than what the model learned. The deletion test is the stronger evidence here: removing the pixels the map ranks highest drops the
      logit much faster than removing the brightest ink.</p>`;
  } catch { $('committed').textContent = 'Open through a web server (npm run demo) to load results.json.'; }
}
init();
