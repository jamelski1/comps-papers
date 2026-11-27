// Transfer Lab core: a small MLP with 3 blocks + head, per-block freeze support.
// Mirrors the Yosinski et al. (2014) notebook experiment on Fashion-MNIST.
// Plain JavaScript, no dependencies. Works in the browser and in Node for testing.

function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

function randn(rng) {
  // Box-Muller
  let u = 0, v = 0;
  while (u === 0) u = rng();
  while (v === 0) v = rng();
  return Math.sqrt(-2.0 * Math.log(u)) * Math.cos(2.0 * Math.PI * v);
}

class Dense {
  constructor(nIn, nOut, rng) {
    this.nIn = nIn; this.nOut = nOut;
    const scale = Math.sqrt(2 / nIn); // He init for ReLU layers
    this.W = new Float32Array(nIn * nOut);
    for (let i = 0; i < this.W.length; i++) this.W[i] = randn(rng) * scale;
    this.b = new Float32Array(nOut);
    this.trainable = true;
    // Adam state
    this.mW = new Float32Array(this.W.length); this.vW = new Float32Array(this.W.length);
    this.mb = new Float32Array(nOut); this.vb = new Float32Array(nOut);
    this.t = 0;
    // scratch for backward
    this.gW = new Float32Array(this.W.length); this.gb = new Float32Array(nOut);
  }
  cloneWeightsFrom(other) {
    this.W.set(other.W); this.b.set(other.b);
    this.mW.fill(0); this.vW.fill(0); this.mb.fill(0); this.vb.fill(0); this.t = 0;
  }
}

// Network: input 196 -> Block1 128 (ReLU) -> Block2 96 (ReLU) -> Block3 64 (ReLU) -> Head 5 (softmax)
const BLOCK_SIZES = [128, 96, 64];

function makeNet(rng) {
  const blocks = [];
  let prev = 196;
  for (const size of BLOCK_SIZES) { blocks.push(new Dense(prev, size, rng)); prev = size; }
  const head = new Dense(prev, 5, rng);
  return { blocks, head };
}

function allLayers(net) { return [...net.blocks, net.head]; }

// Forward pass for one example. Returns {probs, cache} where cache holds per-layer input/z/a.
function forward(net, x) {
  const cache = [];
  let a = x;
  const layers = allLayers(net);
  for (let li = 0; li < layers.length; li++) {
    const L = layers[li];
    const z = new Float32Array(L.nOut);
    for (let j = 0; j < L.nOut; j++) {
      let s = L.b[j];
      for (let i = 0; i < L.nIn; i++) s += a[i] * L.W[i * L.nOut + j];
      z[j] = s;
    }
    let out;
    if (li < layers.length - 1) {
      out = new Float32Array(L.nOut);
      for (let j = 0; j < L.nOut; j++) out[j] = z[j] > 0 ? z[j] : 0;
    } else {
      // softmax
      out = new Float32Array(L.nOut);
      let mx = -Infinity; for (let j = 0; j < L.nOut; j++) mx = Math.max(mx, z[j]);
      let sum = 0;
      for (let j = 0; j < L.nOut; j++) { out[j] = Math.exp(z[j] - mx); sum += out[j]; }
      for (let j = 0; j < L.nOut; j++) out[j] /= sum;
    }
    cache.push({ input: a, z, out });
    a = out;
  }
  return { probs: a, cache };
}

function predict(net, x) {
  const { probs } = forward(net, x);
  let best = 0;
  for (let j = 1; j < probs.length; j++) if (probs[j] > probs[best]) best = j;
  return best;
}

function accuracy(net, xs, ys) {
  let correct = 0;
  for (let k = 0; k < xs.length; k++) if (predict(net, xs[k]) === ys[k]) correct++;
  return correct / xs.length;
}

// One minibatch step. Gradients are computed for every layer (so error still
// flows through frozen layers), but Adam updates only layers marked trainable.
function trainBatch(net, xs, ys, batchIdx, lr) {
  const layers = allLayers(net);
  for (const L of layers) { L.gW.fill(0); L.gb.fill(0); }
  let loss = 0;
  for (const k of batchIdx) {
    const { probs, cache } = forward(net, xs[k]);
    const y = ys[k];
    loss += -Math.log(Math.max(probs[y], 1e-12));
    // delta at output (softmax + cross-entropy)
    let delta = Float32Array.from(probs);
    delta[y] -= 1;
    for (let li = layers.length - 1; li >= 0; li--) {
      const L = layers[li];
      const { input, z } = cache[li];
      const isHead = li === layers.length - 1;
      // accumulate grads
      for (let i = 0; i < L.nIn; i++) {
        const ai = input[i];
        if (ai !== 0) for (let j = 0; j < L.nOut; j++) L.gW[i * L.nOut + j] += ai * delta[j];
      }
      for (let j = 0; j < L.nOut; j++) L.gb[j] += delta[j];
      if (li > 0) {
        // propagate to previous layer output, then through its ReLU
        const prevZ = cache[li - 1].z;
        const dPrev = new Float32Array(L.nIn);
        for (let i = 0; i < L.nIn; i++) {
          let s = 0;
          for (let j = 0; j < L.nOut; j++) s += delta[j] * L.W[i * L.nOut + j];
          dPrev[i] = prevZ[i] > 0 ? s : 0;
        }
        delta = dPrev;
      }
    }
  }
  const n = batchIdx.length;
  const b1 = 0.9, b2 = 0.999, eps = 1e-8;
  for (const L of layers) {
    if (!L.trainable) continue;
    L.t += 1;
    const bc1 = 1 - Math.pow(b1, L.t), bc2 = 1 - Math.pow(b2, L.t);
    for (let i = 0; i < L.W.length; i++) {
      const g = L.gW[i] / n;
      L.mW[i] = b1 * L.mW[i] + (1 - b1) * g;
      L.vW[i] = b2 * L.vW[i] + (1 - b2) * g * g;
      L.W[i] -= lr * (L.mW[i] / bc1) / (Math.sqrt(L.vW[i] / bc2) + eps);
    }
    for (let j = 0; j < L.nOut; j++) {
      const g = L.gb[j] / n;
      L.mb[j] = b1 * L.mb[j] + (1 - b1) * g;
      L.vb[j] = b2 * L.vb[j] + (1 - b2) * g * g;
      L.b[j] -= lr * (L.mb[j] / bc1) / (Math.sqrt(L.vb[j] / bc2) + eps);
    }
  }
  return loss / n;
}

// Train for `epochs` full passes. onEpoch(epoch, trainLoss, testAcc) is awaited each epoch,
// which lets the browser UI repaint between epochs.
async function trainEpochs(net, data, epochs, lr, rng, onEpoch) {
  const { xTrain, yTrain, xTest, yTest } = data;
  const idx = Array.from({ length: xTrain.length }, (_, i) => i);
  const history = [];
  for (let e = 0; e < epochs; e++) {
    // shuffle
    for (let i = idx.length - 1; i > 0; i--) {
      const j = Math.floor(rng() * (i + 1));
      [idx[i], idx[j]] = [idx[j], idx[i]];
    }
    let totalLoss = 0, batches = 0;
    for (let s = 0; s < idx.length; s += 32) {
      totalLoss += trainBatch(net, xTrain, yTrain, idx.slice(s, s + 32), lr);
      batches++;
    }
    const acc = accuracy(net, xTest, yTest);
    history.push(acc);
    if (onEpoch) await onEpoch(e + 1, totalLoss / batches, acc);
  }
  return history;
}

// Build a Task B network from a trained base: copy the first nBlocks blocks,
// set each copied block frozen or trainable per frozenFlags, random-init the rest,
// always a fresh trainable head (Task B has different classes).
function transferNet(base, nBlocks, frozenFlags, rng) {
  const net = makeNet(rng);
  for (let i = 0; i < nBlocks; i++) {
    net.blocks[i].cloneWeightsFrom(base.blocks[i]);
    net.blocks[i].trainable = !frozenFlags[i];
  }
  return net;
}

function setAllTrainable(net) { for (const L of allLayers(net)) L.trainable = true; }

// ---- Data decoding ----
function b64ToBytes(b64) {
  if (typeof Buffer !== 'undefined') return new Uint8Array(Buffer.from(b64, 'base64'));
  const bin = atob(b64);
  const out = new Uint8Array(bin.length);
  for (let i = 0; i < bin.length; i++) out[i] = bin.charCodeAt(i);
  return out;
}

function decodeTask(task) {
  const toExamples = (b64, labels) => {
    const bytes = b64ToBytes(b64);
    const xs = [];
    for (let k = 0; k < labels.length; k++) {
      const img = new Float32Array(196);
      for (let p = 0; p < 196; p++) img[p] = bytes[k * 196 + p] / 255;
      xs.push(img);
    }
    return { xs, ys: labels };
  };
  const tr = toExamples(task.trainImages, task.trainLabels);
  const te = toExamples(task.testImages, task.testLabels);
  return { xTrain: tr.xs, yTrain: tr.ys, xTest: te.xs, yTest: te.ys };
}

function decodeAll(data) {
  return { A: decodeTask(data.A), B: decodeTask(data.B) };
}

if (typeof module !== 'undefined') {
  module.exports = { mulberry32, makeNet, accuracy, trainEpochs, transferNet, setAllTrainable, decodeAll, BLOCK_SIZES };
}
