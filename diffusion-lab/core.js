// Diffusion Lab core: tiny autoencoder + latent-space DDPM, dependency-free.
// The paper's recipe in miniature: compress pictures into a small latent
// vector with an autoencoder, run the diffusion process in that latent
// space (far fewer numbers per step), decode at the end.

function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Gaussian sampler (Box-Muller with a spare value).
function makeGauss(rng) {
  let spare = null;
  return function () {
    if (spare !== null) { const v = spare; spare = null; return v; }
    let u = 0, v = 0, s = 0;
    do { u = rng() * 2 - 1; v = rng() * 2 - 1; s = u * u + v * v; } while (s >= 1 || s === 0);
    const mul = Math.sqrt(-2 * Math.log(s) / s);
    spare = v * mul;
    return u * mul;
  };
}

// ---- A small MLP with manual backprop and Adam. Last-layer activation is
// 'sigmoid' or 'linear'; hidden layers are ReLU. ----
class MLP {
  constructor(sizes, rng, outAct) {
    this.sizes = sizes;
    this.outAct = outAct || 'linear';
    this.layers = [];
    for (let l = 0; l < sizes.length - 1; l++) {
      const fanIn = sizes[l], fanOut = sizes[l + 1];
      const scale = Math.sqrt(2 / fanIn);
      const W = new Float32Array(fanIn * fanOut);
      for (let i = 0; i < W.length; i++) W[i] = (rng() * 2 - 1) * scale;
      this.layers.push({ W, b: new Float32Array(fanOut), fanIn, fanOut });
    }
    this.adam = this.layers.map(L => ({
      mW: new Float32Array(L.W.length), vW: new Float32Array(L.W.length),
      mb: new Float32Array(L.b.length), vb: new Float32Array(L.b.length)
    }));
    this.t = 0;
  }
  forward(x) {
    this.cache = [x];
    let a = x;
    for (let l = 0; l < this.layers.length; l++) {
      const L = this.layers[l];
      const z = new Float32Array(L.fanOut);
      for (let j = 0; j < L.fanOut; j++) {
        let s = L.b[j];
        for (let i = 0; i < L.fanIn; i++) s += a[i] * L.W[i * L.fanOut + j];
        z[j] = s;
      }
      const isLast = l === this.layers.length - 1;
      const out = new Float32Array(L.fanOut);
      for (let j = 0; j < L.fanOut; j++) {
        if (isLast) out[j] = this.outAct === 'sigmoid' ? 1 / (1 + Math.exp(-z[j])) : z[j];
        else out[j] = z[j] > 0 ? z[j] : 0;
      }
      this.cache.push(out);
      a = out;
    }
    return a;
  }
  // gradOut: dLoss/d(output). Returns dLoss/d(input). Accumulates param grads.
  backward(gradOut) {
    let g = gradOut;
    this.grads = this.layers.map(() => null);
    for (let l = this.layers.length - 1; l >= 0; l--) {
      const L = this.layers[l];
      const aIn = this.cache[l];
      const aOut = this.cache[l + 1];
      const isLast = l === this.layers.length - 1;
      const gz = new Float32Array(L.fanOut);
      for (let j = 0; j < L.fanOut; j++) {
        let d;
        if (isLast) d = this.outAct === 'sigmoid' ? aOut[j] * (1 - aOut[j]) : 1;
        else d = aOut[j] > 0 ? 1 : 0;
        gz[j] = g[j] * d;
      }
      const gW = new Float32Array(L.W.length);
      const gIn = new Float32Array(L.fanIn);
      for (let i = 0; i < L.fanIn; i++) {
        for (let j = 0; j < L.fanOut; j++) {
          gW[i * L.fanOut + j] = aIn[i] * gz[j];
          gIn[i] += L.W[i * L.fanOut + j] * gz[j];
        }
      }
      this.grads[l] = { gW, gb: gz };
      g = gIn;
    }
    return g;
  }
  step(lr) {
    this.t++;
    const b1 = 0.9, b2 = 0.999, eps = 1e-8;
    const bc1 = 1 - Math.pow(b1, this.t), bc2 = 1 - Math.pow(b2, this.t);
    for (let l = 0; l < this.layers.length; l++) {
      const L = this.layers[l], A = this.adam[l], G = this.grads[l];
      for (let i = 0; i < L.W.length; i++) {
        A.mW[i] = b1 * A.mW[i] + (1 - b1) * G.gW[i];
        A.vW[i] = b2 * A.vW[i] + (1 - b2) * G.gW[i] * G.gW[i];
        L.W[i] -= lr * (A.mW[i] / bc1) / (Math.sqrt(A.vW[i] / bc2) + eps);
      }
      for (let j = 0; j < L.b.length; j++) {
        A.mb[j] = b1 * A.mb[j] + (1 - b1) * G.gb[j];
        A.vb[j] = b2 * A.vb[j] + (1 - b2) * G.gb[j] * G.gb[j];
        L.b[j] -= lr * (A.mb[j] / bc1) / (Math.sqrt(A.vb[j] / bc2) + eps);
      }
    }
  }
}

// ---- Autoencoder: encoder 196 -> 128 -> LATENT, decoder LATENT -> 128 -> 196
const LATENT = 32;
function makeAutoencoder(rng) {
  return {
    enc: new MLP([196, 128, LATENT], rng, 'linear'),
    dec: new MLP([LATENT, 128, 196], rng, 'sigmoid')
  };
}
function aeEncode(ae, x) { return ae.enc.forward(x); }
function aeDecode(ae, z) { return ae.dec.forward(z); }
// One training step on a batch of pictures (arrays of 196 values in 0..1).
// Returns mean squared reconstruction error.
function aeTrainBatch(ae, batch, lr) {
  let totalLoss = 0;
  const n = batch.length;
  // accumulate grads manually: run each example, scale grads, average by stepping with summed grads
  const savedGrads = [];
  for (const x of batch) {
    const z = ae.enc.forward(x);
    const out = ae.dec.forward(z);
    const gOut = new Float32Array(196);
    let loss = 0;
    for (let i = 0; i < 196; i++) {
      const d = out[i] - x[i];
      loss += d * d;
      gOut[i] = (2 * d) / (196 * n);
    }
    totalLoss += loss / 196;
    const gz = ae.dec.backward(gOut);
    ae.enc.backward(gz);
    savedGrads.push({ enc: ae.enc.grads, dec: ae.dec.grads });
  }
  // average the accumulated grads into each net's grads, then step
  for (const [net, key] of [[ae.enc, 'enc'], [ae.dec, 'dec']]) {
    net.grads = net.layers.map((L, l) => {
      const gW = new Float32Array(L.W.length), gb = new Float32Array(L.b.length);
      for (const sg of savedGrads) {
        const g = sg[key][l];
        for (let i = 0; i < gW.length; i++) gW[i] += g.gW[i];
        for (let j = 0; j < gb.length; j++) gb[j] += g.gb[j];
      }
      return { gW, gb };
    });
    net.step(lr);
  }
  return totalLoss / n;
}

// ---- Diffusion schedule (DDPM), T steps, linear betas.
const T = 100;
const SCHED = (() => {
  const betas = new Float32Array(T + 1);
  const alphas = new Float32Array(T + 1);
  const alphaBars = new Float32Array(T + 1);
  let ab = 1;
  alphaBars[0] = 1;
  for (let t = 1; t <= T; t++) {
    betas[t] = 1e-4 + (0.02 - 1e-4) * (t - 1) / (T - 1);
    alphas[t] = 1 - betas[t];
    ab *= alphas[t];
    alphaBars[t] = ab;
  }
  return { betas, alphas, alphaBars };
})();

function timeFeats(t) {
  const u = t / T;
  return [u, Math.sin(u * Math.PI), Math.cos(u * Math.PI),
          Math.sin(2 * Math.PI * u), Math.cos(2 * Math.PI * u),
          Math.sin(4 * Math.PI * u), Math.cos(4 * Math.PI * u), u * u];
}

// Denoiser input: latent (32) + time features (8) + class one-hot (4) = 44.
const NCLASS = 4;
function makeDenoiser(rng) { return new MLP([LATENT + 8 + NCLASS, 160, 160, LATENT], rng, 'linear'); }
function denoiserInput(z, t, cls) {
  const inp = new Float32Array(LATENT + 8 + NCLASS);
  inp.set(z, 0);
  inp.set(timeFeats(t), LATENT);
  inp[LATENT + 8 + cls] = 1;
  return inp;
}
// Add noise to a standardized latent at step t. Returns {zt, eps}.
function qSample(z0, t, gauss) {
  const ab = SCHED.alphaBars[t];
  const s0 = Math.sqrt(ab), s1 = Math.sqrt(1 - ab);
  const zt = new Float32Array(LATENT), eps = new Float32Array(LATENT);
  for (let i = 0; i < LATENT; i++) { eps[i] = gauss(); zt[i] = s0 * z0[i] + s1 * eps[i]; }
  return { zt, eps };
}
// One denoiser training step on a batch of {z, cls}. Returns mean eps-MSE.
function denoiserTrainBatch(net, batch, rng, gauss, lr) {
  let totalLoss = 0;
  const n = batch.length;
  const saved = [];
  for (const item of batch) {
    const t = 1 + Math.floor(rng() * T);
    const { zt, eps } = qSample(item.z, t, gauss);
    const pred = net.forward(denoiserInput(zt, t, item.cls));
    const g = new Float32Array(LATENT);
    let loss = 0;
    for (let i = 0; i < LATENT; i++) {
      const d = pred[i] - eps[i];
      loss += d * d;
      g[i] = (2 * d) / (LATENT * n);
    }
    totalLoss += loss / LATENT;
    net.backward(g);
    saved.push(net.grads);
  }
  net.grads = net.layers.map((L, l) => {
    const gW = new Float32Array(L.W.length), gb = new Float32Array(L.b.length);
    for (const sg of saved) {
      for (let i = 0; i < gW.length; i++) gW[i] += sg[l].gW[i];
      for (let j = 0; j < gb.length; j++) gb[j] += sg[l].gb[j];
    }
    return { gW, gb };
  });
  net.step(lr);
  return totalLoss / n;
}
// Reverse process: start from pure noise, denoise step by step.
// onStep(t, z) is called with the current latent (standardized space).
function pSample(net, cls, gauss, onStep) {
  let z = new Float32Array(LATENT);
  for (let i = 0; i < LATENT; i++) z[i] = gauss();
  if (onStep) onStep(T, z);
  for (let t = T; t >= 1; t--) {
    const pred = net.forward(denoiserInput(z, t, cls));
    const beta = SCHED.betas[t], alpha = SCHED.alphas[t], ab = SCHED.alphaBars[t];
    // Implied clean latent, clipped to the range real latents live in.
    // This stabilizes sampling a lot in small models.
    const s0 = Math.sqrt(ab), s1 = Math.sqrt(1 - ab);
    const z0 = new Float32Array(LATENT);
    for (let i = 0; i < LATENT; i++) z0[i] = Math.max(-3, Math.min(3, (z[i] - s1 * pred[i]) / s0));
    const coef = beta / Math.sqrt(1 - ab);
    const mean = new Float32Array(LATENT);
    for (let i = 0; i < LATENT; i++) mean[i] = (z[i] - coef * ((z[i] - s0 * z0[i]) / s1)) / Math.sqrt(alpha);
    if (t > 1) {
      const sd = Math.sqrt(beta);
      for (let i = 0; i < LATENT; i++) z[i] = mean[i] + sd * gauss();
    } else {
      z = mean;
    }
    if (onStep) onStep(t - 1, z);
  }
  return z;
}

// Latent standardization helpers.
function latentStats(latents) {
  const mean = new Float32Array(LATENT), std = new Float32Array(LATENT);
  for (const z of latents) for (let i = 0; i < LATENT; i++) mean[i] += z[i] / latents.length;
  for (const z of latents) for (let i = 0; i < LATENT; i++) { const d = z[i] - mean[i]; std[i] += d * d / latents.length; }
  for (let i = 0; i < LATENT; i++) std[i] = Math.sqrt(std[i]) || 1;
  return { mean, std };
}
function standardize(z, stats) {
  const out = new Float32Array(LATENT);
  for (let i = 0; i < LATENT; i++) out[i] = (z[i] - stats.mean[i]) / stats.std[i];
  return out;
}
function destandardize(z, stats) {
  const out = new Float32Array(LATENT);
  for (let i = 0; i < LATENT; i++) out[i] = z[i] * stats.std[i] + stats.mean[i];
  return out;
}

// Forward-process demo on raw pixels (same recipe, applied to the picture
// itself so the eye can follow it): values in 0..1, treated as the signal.
function pixelNoiseDemo(img, t, gauss) {
  const ab = SCHED.alphaBars[t];
  const s0 = Math.sqrt(ab), s1 = Math.sqrt(1 - ab);
  const out = new Float32Array(196);
  for (let i = 0; i < 196; i++) {
    const signal = img[i] * 2 - 1; // to -1..1
    let v = s0 * signal + s1 * gauss();
    out[i] = Math.min(1, Math.max(0, (v + 1) / 2));
  }
  return out;
}

function decodeData() {
  const bin = atob(DIFFDATA.images[0]);
  const all = DIFFDATA.images.map(s => {
    const b = atob(s);
    const out = new Float32Array(196);
    for (let i = 0; i < 196; i++) out[i] = b.charCodeAt(i) / 255;
    return out;
  });
  return { images: all, labels: DIFFDATA.labels, classes: DIFFDATA.classes };
}

if (typeof module !== 'undefined') {
  module.exports = { mulberry32, makeGauss, MLP, makeAutoencoder, aeEncode, aeDecode, aeTrainBatch,
    LATENT, T, SCHED, makeDenoiser, qSample, denoiserTrainBatch, pSample,
    latentStats, standardize, destandardize, pixelNoiseDemo, NCLASS };
}
