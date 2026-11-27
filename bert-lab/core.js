// BERT Lab core: a tiny but real transformer encoder trained with the
// paper's two tasks, masked language modeling (MLM) and next sentence
// prediction (NSP). WordPiece tokenization, token + segment + position
// embeddings, bidirectional multi-head attention, GELU feed-forward,
// post-attention layer norm, weight-tied MLM head. Manual backprop,
// gradient-checked in Node before shipping.

function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ---------------- Corpus: 8 mini-documents of 6 sentences each.
// Consecutive sentences inside a document are the true NSP pairs.
const DOCS = [
  ["the student opens her laptop in the morning", "she reads the paper about neural networks", "the paper explains how layers learn features", "she takes notes in a small notebook", "later she explains the idea to her friend", "her friend asks a good question about the model"],
  ["the chef washes the rice in a big pot", "he adds water and a little salt", "the pot sits on the stove and begins to boil", "steam rises from the hot rice", "he serves the rice with beans and chicken", "the family eats dinner together at the table"],
  ["the ocean waves roll onto the sandy beach", "a small boat moves slowly across the water", "the fisherman watches the sky for dark clouds", "the wind grows stronger in the afternoon", "the boat returns safely to the harbor", "the fisherman sells the fish at the market"],
  ["the gardener plants seeds in the dark soil", "she waters the garden every morning", "small green leaves appear after a week", "the sun helps the young plants grow", "soon the tomatoes turn red and sweet", "she shares the vegetables with her neighbors"],
  ["the old library stands near the city park", "students read quietly at the long tables", "the librarian helps a boy find a book", "the book tells a story about a brave sailor", "the boy reads the story in one afternoon", "he returns the book the next week"],
  ["the boy rides his bicycle to school", "the road climbs a small green hill", "he rings the bell at the corner", "his friends wait near the school gate", "they park the bicycles in a long row", "the first lesson begins at nine"],
  ["snow falls quietly on the winter morning", "the children wear warm coats and gloves", "they build a tall snowman in the yard", "the snowman has a carrot for a nose", "hot soup waits for them inside the house", "the children drink the soup and laugh"],
  ["the engineer studies the robot on the table", "the robot moves its arm toward the cup", "a camera helps the robot see the cup", "the robot lifts the cup without breaking it", "the team writes down the result of the test", "tomorrow they will teach the robot a new task"]
];
const SENTENCES = DOCS.flat();

// ---------------- WordPiece vocabulary, built from the corpus.
// Special tokens, every corpus word, common continuation pieces, and
// single characters so new words can still be split into pieces.
const SPECIALS = ['[PAD]', '[UNK]', '[CLS]', '[SEP]', '[MASK]'];
function buildVocab() {
  const words = new Set();
  for (const s of SENTENCES) for (const w of s.split(' ')) words.add(w);
  const suffixes = ['ing', 'ed', 'er', 'ly', 'es', 's', 'tion', 'ment', 'ness', 'able', 'est', 'al', 'y'];
  const vocab = [...SPECIALS];
  const seen = new Set(vocab);
  const add = t => { if (!seen.has(t)) { seen.add(t); vocab.push(t); } };
  for (const w of [...words].sort()) add(w);
  for (const suf of suffixes) add('##' + suf);
  for (const w of words) {
    for (const suf of suffixes) {
      if (w.length > suf.length + 2 && w.endsWith(suf)) add(w.slice(0, w.length - suf.length));
    }
  }
  for (let c = 97; c <= 122; c++) { add(String.fromCharCode(c)); add('##' + String.fromCharCode(c)); }
  return { vocab, id: new Map(vocab.map((t, i) => [t, i])) };
}
const VOCAB = buildVocab();
const PAD = 0, UNK = 1, CLS = 2, SEP = 3, MASK = 4;

// Greedy longest-match-first WordPiece for one word (no specials added).
function tokenizeWord(word) {
  word = word.toLowerCase().replace(/[^a-z]/g, '');
  if (!word) return [];
  if (VOCAB.id.has(word)) return [word];
  const out = [];
  let start = 0;
  while (start < word.length) {
    let end = word.length, found = null;
    while (end > start) {
      const piece = (start === 0 ? '' : '##') + word.slice(start, end);
      if (VOCAB.id.has(piece)) { found = piece; break; }
      end--;
    }
    if (!found) return ['[UNK]'];
    out.push(found);
    start = end;
  }
  return out;
}
function tokenize(text) {
  const out = [];
  for (const w of text.split(/\s+/)) out.push(...tokenizeWord(w));
  return out;
}
// Encode a sentence pair (or single sentence when bText is null) with
// [CLS] A [SEP] B [SEP], segment ids, padded to maxLen.
const MAXLEN = 22;
function encodePair(aText, bText) {
  const a = tokenize(aText), b = bText ? tokenize(bText) : [];
  const tokens = ['[CLS]', ...a, '[SEP]', ...b, ...(bText ? ['[SEP]'] : [])];
  const segs = tokens.map((_, i) => (bText && i > a.length + 1) ? 1 : 0);
  const ids = tokens.map(t => VOCAB.id.get(t));
  while (ids.length < MAXLEN) { ids.push(PAD); segs.push(0); tokens.push('[PAD]'); }
  return { ids: ids.slice(0, MAXLEN), segs: segs.slice(0, MAXLEN), tokens: tokens.slice(0, MAXLEN) };
}

// ---------------- Tiny transformer.
function mat(rows, cols, rng, scale) {
  const a = new Float32Array(rows * cols);
  const s = scale || Math.sqrt(2 / rows);
  for (let i = 0; i < a.length; i++) a[i] = (rng() * 2 - 1) * s;
  return a;
}
class Param {
  constructor(data) {
    this.data = data;
    this.grad = new Float32Array(data.length);
    this.m = new Float32Array(data.length);
    this.v = new Float32Array(data.length);
  }
}
class TinyBERT {
  constructor(cfg, rng) {
    this.cfg = Object.assign({ D: 32, H: 2, F: 64, L: 2, V: VOCAB.vocab.length, maxLen: MAXLEN }, cfg);
    const { D, F, L, V, maxLen } = this.cfg;
    this.params = [];
    const P = (data) => { const p = new Param(data); this.params.push(p); return p; };
    this.tokEmb = P(mat(V, D, rng, 0.5));
    this.posEmb = P(mat(maxLen, D, rng, 0.5));
    this.segEmb = P(mat(2, D, rng, 0.5));
    this.embLN = { g: P(new Float32Array(D).fill(1)), b: P(new Float32Array(D)) };
    this.layers = [];
    for (let l = 0; l < L; l++) {
      this.layers.push({
        Wq: P(mat(D, D, rng)), Wk: P(mat(D, D, rng)), Wv: P(mat(D, D, rng)), Wo: P(mat(D, D, rng)),
        bq: P(new Float32Array(D)), bk: P(new Float32Array(D)), bv: P(new Float32Array(D)), bo: P(new Float32Array(D)),
        ln1: { g: P(new Float32Array(D).fill(1)), b: P(new Float32Array(D)) },
        W1: P(mat(D, F, rng)), b1: P(new Float32Array(F)),
        W2: P(mat(F, D, rng)), b2: P(new Float32Array(D)),
        ln2: { g: P(new Float32Array(D).fill(1)), b: P(new Float32Array(D)) }
      });
    }
    this.mlmBias = P(new Float32Array(V));
    this.nspW = P(mat(D, 2, rng));
    this.nspB = P(new Float32Array(2));
    this.adamT = 0;
  }
  // x: [len x D] as array of Float32Array rows. Linear with W [in x out] stored flat row-major by input.
  lin(rows, W, b) {
    const inD = rows[0].length;
    const outD = b.data.length;
    const Wd = W.data;
    return rows.map(r => {
      const o = new Float32Array(outD);
      for (let j = 0; j < outD; j++) {
        let s = b.data[j];
        for (let i = 0; i < inD; i++) s += r[i] * Wd[i * outD + j];
        o[j] = s;
      }
      return o;
    });
  }
  linBackward(dOut, rows, W) {
    const inD = rows[0].length, outD = dOut[0].length;
    const Wd = W.data;
    for (let t = 0; t < rows.length; t++) {
      for (let i = 0; i < inD; i++) {
        for (let j = 0; j < outD; j++) W.grad[i * outD + j] += rows[t][i] * dOut[t][j];
      }
      for (let j = 0; j < outD; j++) { /* bias grad added by caller via this._db */ }
    }
    const dx = rows.map(() => new Float32Array(inD));
    for (let t = 0; t < rows.length; t++) {
      for (let j = 0; j < outD; j++) {
        for (let i = 0; i < inD; i++) dx[t][i] += dOut[t][j] * Wd[i * outD + j];
      }
    }
    return dx;
  }
  addBiasGrad(param, dOut) {
    for (let t = 0; t < dOut.length; t++) for (let j = 0; j < dOut[t].length; j++) param.grad[j] += dOut[t][j];
  }
  lnForward(rows, ln) {
    const D = rows[0].length;
    const stats = [], out = [];
    for (const r of rows) {
      let mean = 0; for (const v of r) mean += v / D;
      let varr = 0; for (const v of r) varr += (v - mean) * (v - mean) / D;
      const sd = Math.sqrt(varr + 1e-5);
      const norm = new Float32Array(D), o = new Float32Array(D);
      for (let i = 0; i < D; i++) { norm[i] = (r[i] - mean) / sd; o[i] = norm[i] * ln.g.data[i] + ln.b.data[i]; }
      stats.push({ mean, sd, norm });
      out.push(o);
    }
    return { out, stats };
  }
  lnBackward(dOut, rows, ln, stats) {
    const D = rows[0].length;
    const dx = [];
    for (let t = 0; t < rows.length; t++) {
      const { mean, sd, norm } = stats[t];
      const dNorm = new Float32Array(D);
      for (let i = 0; i < D; i++) {
        ln.g.grad[i] += dOut[t][i] * norm[i];
        ln.b.grad[i] += dOut[t][i];
        dNorm[i] = dOut[t][i] * ln.g.data[i];
      }
      let sumDN = 0, sumDNx = 0;
      for (let i = 0; i < D; i++) { sumDN += dNorm[i]; sumDNx += dNorm[i] * norm[i]; }
      const row = new Float32Array(D);
      for (let i = 0; i < D; i++) row[i] = (dNorm[i] - sumDN / D - norm[i] * sumDNx / D) / sd;
      dx.push(row);
    }
    return dx;
  }
  gelu(x) {
    const c = Math.sqrt(2 / Math.PI);
    return 0.5 * x * (1 + Math.tanh(c * (x + 0.044715 * x * x * x)));
  }
  geluDeriv(x) {
    const c = Math.sqrt(2 / Math.PI), a = 0.044715;
    const u = c * (x + a * x * x * x);
    const th = Math.tanh(u);
    return 0.5 * (1 + th) + 0.5 * x * (1 - th * th) * c * (1 + 3 * a * x * x);
  }
  forward(ids, segs) {
    const { D, H } = this.cfg;
    const len = ids.length;
    const Dh = D / H;
    const cache = { len, layerCaches: [] };
    // embeddings
    let rows = [];
    for (let t = 0; t < len; t++) {
      const r = new Float32Array(D);
      for (let i = 0; i < D; i++) r[i] = this.tokEmb.data[ids[t] * D + i] + this.posEmb.data[t * D + i] + this.segEmb.data[segs[t] * D + i];
      rows.push(r);
    }
    const embLN = this.lnForward(rows, this.embLN);
    cache.embPre = rows;
    rows = embLN.out;
    cache.embLNStats = embLN.stats;
    cache.embPre2 = [];
    for (let t = 0; t < len; t++) {
      const r = new Float32Array(D);
      for (let i = 0; i < D; i++) r[i] = this.tokEmb.data[ids[t] * D + i] + this.posEmb.data[t * D + i] + this.segEmb.data[segs[t] * D + i];
      cache.embPre2.push(r);
    }
    for (const layer of this.layers) {
      const lc = {};
      const Q = this.lin(rows, layer.Wq, layer.bq);
      const K = this.lin(rows, layer.Wk, layer.bk);
      const Vv = this.lin(rows, layer.Wv, layer.bv);
      // attention per head
      const attnOut = rows.map(() => new Float32Array(D));
      lc.heads = [];
      for (let h = 0; h < H; h++) {
        const off = h * Dh;
        const S = [], A = [];
        for (let i = 0; i < len; i++) {
          const srow = new Float32Array(len);
          let mx = -Infinity;
          for (let j = 0; j < len; j++) {
            let s = 0;
            for (let d = 0; d < Dh; d++) s += Q[i][off + d] * K[j][off + d];
            s = s / Math.sqrt(Dh);
            if (ids[j] === PAD) s = -1e9;
            srow[j] = s; if (s > mx) mx = s;
          }
          let sum = 0;
          const arow = new Float32Array(len);
          for (let j = 0; j < len; j++) { arow[j] = Math.exp(srow[j] - mx); sum += arow[j]; }
          for (let j = 0; j < len; j++) arow[j] /= sum;
          S.push(srow); A.push(arow);
        }
        for (let i = 0; i < len; i++) {
          for (let d = 0; d < Dh; d++) {
            let s = 0;
            for (let j = 0; j < len; j++) s += A[i][j] * Vv[j][off + d];
            attnOut[i][off + d] = s;
          }
        }
        lc.heads.push({ A });
      }
      const attnProj = this.lin(attnOut, layer.Wo, layer.bo);
      const res1 = rows.map((r, t) => { const o = new Float32Array(D); for (let i = 0; i < D; i++) o[i] = r[i] + attnProj[t][i]; return o; });
      const ln1 = this.lnForward(res1, layer.ln1);
      const ffIn = ln1.out;
      const hidden = this.lin(ffIn, layer.W1, layer.b1);
      const hiddenAct = hidden.map(r => r.map(v => this.gelu(v)));
      const ffOut = this.lin(hiddenAct, layer.W2, layer.b2);
      const res2 = ffIn.map((r, t) => { const o = new Float32Array(D); for (let i = 0; i < D; i++) o[i] = r[i] + ffOut[t][i]; return o; });
      const ln2 = this.lnForward(res2, layer.ln2);
      lc.Q = Q; lc.K = K; lc.Vv = Vv; lc.attnOut = attnOut; lc.inRows = rows;
      lc.ln1Stats = ln1.stats; lc.res1 = res1; lc.ffIn = ffIn;
      lc.hidden = hidden; lc.hiddenAct = hiddenAct; lc.ln2Stats = ln2.stats; lc.res2 = res2;
      rows = ln2.out;
      cache.layerCaches.push(lc);
    }
    cache.final = rows;
    this.cache = cache;
    return rows;
  }
  // Loss + backward. mlmTargets: array len, -1 = ignore, else true token id.
  // nspTarget: 0/1 or -1 to skip. Returns {loss, mlmAcc, nspAcc, mlmCount}.
  lossAndBackward(ids, segs, mlmTargets, nspTarget) {
    const { D, H, V } = this.cfg;
    const Dh = D / H;
    const rows = this.forward(ids, segs);
    const cache = this.cache;
    const len = ids.length;
    const dRows = rows.map(() => new Float32Array(D));
    let loss = 0, mlmCorrect = 0, mlmCount = 0, nspCorrect = -1;
    for (let t = 0; t < len; t++) if (mlmTargets[t] >= 0) mlmCount++;
    const mlmScale = mlmCount ? 1 / mlmCount : 0;
    // MLM head (tied embeddings)
    for (let t = 0; t < len; t++) {
      if (mlmTargets[t] < 0) continue;
      const logits = new Float32Array(V);
      let mx = -Infinity;
      for (let v = 0; v < V; v++) {
        let s = this.mlmBias.data[v];
        for (let i = 0; i < D; i++) s += rows[t][i] * this.tokEmb.data[v * D + i];
        logits[v] = s; if (s > mx) mx = s;
      }
      let sum = 0;
      const probs = new Float32Array(V);
      for (let v = 0; v < V; v++) { probs[v] = Math.exp(logits[v] - mx); sum += probs[v]; }
      for (let v = 0; v < V; v++) probs[v] /= sum;
      loss += -Math.log(probs[mlmTargets[t]] + 1e-12);
      let best = 0;
      for (let v = 0; v < V; v++) if (probs[v] > probs[best]) best = v;
      if (best === mlmTargets[t]) mlmCorrect++;
      for (let v = 0; v < V; v++) {
        const g = (probs[v] - (v === mlmTargets[t] ? 1 : 0)) * mlmScale;
        this.mlmBias.grad[v] += g;
        for (let i = 0; i < D; i++) {
          this.tokEmb.grad[v * D + i] += g * rows[t][i];
          dRows[t][i] += g * this.tokEmb.data[v * D + i];
        }
      }
    }
    if (mlmCount) loss = loss / mlmCount;
    // NSP head on [CLS] row
    if (nspTarget >= 0) {
      const cls = rows[0];
      const logits = [0, 1].map(j => {
        let s = this.nspB.data[j];
        for (let i = 0; i < D; i++) s += cls[i] * this.nspW.data[i * 2 + j];
        return s;
      });
      const mx = Math.max(...logits);
      const ex = logits.map(v => Math.exp(v - mx));
      const probs = ex.map(v => v / (ex[0] + ex[1]));
      loss += -Math.log(probs[nspTarget] + 1e-12);
      nspCorrect = (probs[1] > probs[0] ? 1 : 0) === nspTarget ? 1 : 0;
      for (let j = 0; j < 2; j++) {
        const g = probs[j] - (j === nspTarget ? 1 : 0);
        this.nspB.grad[j] += g;
        for (let i = 0; i < D; i++) {
          this.nspW.grad[i * 2 + j] += g * cls[i];
          dRows[0][i] += g * this.nspW.data[i * 2 + j];
        }
      }
    }
    // ---- backward through layers (reverse) ----
    let dX = dRows;
    for (let li = this.layers.length - 1; li >= 0; li--) {
      const layer = this.layers[li];
      const lc = cache.layerCaches[li];
      // ln2 backward
      let dRes2 = this.lnBackward(dX, lc.res2, layer.ln2, lc.ln2Stats);
      // res2 = ffIn + ffOut
      let dFFIn = dRes2.map(r => Float32Array.from(r));
      const dFFOut = dRes2;
      // ffOut = lin(hiddenAct, W2, b2)
      this.addBiasGrad(layer.b2, dFFOut);
      const dHiddenAct = this.linBackward(dFFOut, lc.hiddenAct, layer.W2);
      const dHidden = dHiddenAct.map((r, t) => r.map((v, i) => v * this.geluDeriv(lc.hidden[t][i])));
      this.addBiasGrad(layer.b1, dHidden);
      const dFFInFromFF = this.linBackward(dHidden, lc.ffIn, layer.W1);
      for (let t = 0; t < len; t++) for (let i = 0; i < D; i++) dFFIn[t][i] += dFFInFromFF[t][i];
      // ln1 backward
      const dRes1 = this.lnBackward(dFFIn, lc.res1, layer.ln1, lc.ln1Stats);
      // res1 = inRows + attnProj
      let dIn = dRes1.map(r => Float32Array.from(r));
      const dAttnProj = dRes1;
      this.addBiasGrad(layer.bo, dAttnProj);
      const dAttnOut = this.linBackward(dAttnProj, lc.attnOut, layer.Wo);
      // attention backward per head
      const dQ = lc.Q.map(() => new Float32Array(D));
      const dK = lc.K.map(() => new Float32Array(D));
      const dV = lc.Vv.map(() => new Float32Array(D));
      for (let h = 0; h < H; h++) {
        const off = h * Dh;
        const A = lc.heads[h].A;
        const dA = [], dS = [];
        for (let i = 0; i < len; i++) {
          const dArow = new Float32Array(len);
          for (let j = 0; j < len; j++) {
            let s = 0;
            for (let d = 0; d < Dh; d++) s += dAttnOut[i][off + d] * lc.Vv[j][off + d];
            dArow[j] = s;
          }
          dA.push(dArow);
        }
        for (let i = 0; i < len; i++) {
          let dot = 0;
          for (let j = 0; j < len; j++) dot += dA[i][j] * A[i][j];
          const dSrow = new Float32Array(len);
          for (let j = 0; j < len; j++) dSrow[j] = A[i][j] * (dA[i][j] - dot) / Math.sqrt(Dh);
          dS.push(dSrow);
        }
        for (let i = 0; i < len; i++) {
          for (let j = 0; j < len; j++) {
            for (let d = 0; d < Dh; d++) {
              dQ[i][off + d] += dS[i][j] * lc.K[j][off + d];
              dK[j][off + d] += dS[i][j] * lc.Q[i][off + d];
              dV[j][off + d] += A[i][j] * dAttnOut[i][off + d];
            }
          }
        }
      }
      this.addBiasGrad(layer.bq, dQ);
      this.addBiasGrad(layer.bk, dK);
      this.addBiasGrad(layer.bv, dV);
      const dInQ = this.linBackward(dQ, lc.inRows, layer.Wq);
      const dInK = this.linBackward(dK, lc.inRows, layer.Wk);
      const dInV = this.linBackward(dV, lc.inRows, layer.Wv);
      for (let t = 0; t < len; t++) for (let i = 0; i < D; i++) dIn[t][i] += dInQ[t][i] + dInK[t][i] + dInV[t][i];
      dX = dIn;
    }
    // embedding LN backward
    const dEmbPre = this.lnBackward(dX, cache.embPre2, this.embLN, cache.embLNStats);
    for (let t = 0; t < len; t++) {
      for (let i = 0; i < D; i++) {
        this.tokEmb.grad[ids[t] * D + i] += dEmbPre[t][i];
        this.posEmb.grad[t * D + i] += dEmbPre[t][i];
        this.segEmb.grad[segs[t] * D + i] += dEmbPre[t][i];
      }
    }
    return { loss, mlmAcc: mlmCount ? mlmCorrect / mlmCount : 0, mlmCount, nspCorrect };
  }
  zeroGrads() { for (const p of this.params) p.grad.fill(0); }
  step(lr) {
    this.adamT++;
    const b1 = 0.9, b2 = 0.999, eps = 1e-8;
    const bc1 = 1 - Math.pow(b1, this.adamT), bc2 = 1 - Math.pow(b2, this.adamT);
    for (const p of this.params) {
      for (let i = 0; i < p.data.length; i++) {
        p.m[i] = b1 * p.m[i] + (1 - b1) * p.grad[i];
        p.v[i] = b2 * p.v[i] + (1 - b2) * p.grad[i] * p.grad[i];
        p.data[i] -= lr * (p.m[i] / bc1) / (Math.sqrt(p.v[i] / bc2) + eps);
      }
    }
  }
  // Inference helpers -------------------------------------------------
  predictMasked(ids, segs) {
    const rows = this.forward(ids, segs);
    const { D, V } = this.cfg;
    const out = [];
    for (let t = 0; t < ids.length; t++) {
      if (ids[t] !== MASK) { out.push(null); continue; }
      const logits = new Float32Array(V);
      let mx = -Infinity;
      for (let v = 0; v < V; v++) {
        let s = this.mlmBias.data[v];
        for (let i = 0; i < D; i++) s += rows[t][i] * this.tokEmb.data[v * D + i];
        logits[v] = s; if (s > mx) mx = s;
      }
      let sum = 0;
      const probs = new Float32Array(V);
      for (let v = 0; v < V; v++) { probs[v] = Math.exp(logits[v] - mx); sum += probs[v]; }
      for (let v = 0; v < V; v++) probs[v] /= sum;
      const top = [...probs.keys()].sort((a, b) => probs[b] - probs[a]).slice(0, 5)
        .map(v => ({ token: VOCAB.vocab[v], prob: probs[v] }));
      out.push(top);
    }
    return out;
  }
  predictNSP(ids, segs) {
    const rows = this.forward(ids, segs);
    const { D } = this.cfg;
    const cls = rows[0];
    const logits = [0, 1].map(j => {
      let s = this.nspB.data[j];
      for (let i = 0; i < D; i++) s += cls[i] * this.nspW.data[i * 2 + j];
      return s;
    });
    const mx = Math.max(...logits);
    const e0 = Math.exp(logits[0] - mx), e1 = Math.exp(logits[1] - mx);
    return e1 / (e0 + e1);
  }
  attentionMaps(ids, segs) {
    this.forward(ids, segs);
    return this.cache.layerCaches.map(lc => lc.heads.map(h => h.A));
  }
}

// ---------------- Training example builders.
// MLM masking with the paper's 80/10/10 rule.
function maskTokens(ids, rng) {
  const input = [...ids], targets = new Array(ids.length).fill(-1);
  for (let t = 0; t < ids.length; t++) {
    if (ids[t] === PAD || ids[t] === CLS || ids[t] === SEP) continue;
    if (rng() < 0.15) {
      targets[t] = ids[t];
      const r = rng();
      if (r < 0.8) input[t] = MASK;
      else if (r < 0.9) input[t] = 5 + Math.floor(rng() * (VOCAB.vocab.length - 5));
      // else leave unchanged
    }
  }
  // guarantee at least one masked token per example when possible
  if (!targets.some(v => v >= 0)) {
    const cand = ids.map((v, i) => i).filter(i => ids[i] !== PAD && ids[i] !== CLS && ids[i] !== SEP);
    if (cand.length) {
      const t = cand[Math.floor(rng() * cand.length)];
      targets[t] = ids[t]; input[t] = MASK;
    }
  }
  return { input, targets };
}
function buildExamples(rng) {
  const ex = [];
  // MLM-only: single sentences
  for (const s of SENTENCES) {
    const { ids, segs } = encodePair(s, null);
    const { input, targets } = maskTokens(ids, rng);
    ex.push({ ids: input, segs, targets, nsp: -1 });
  }
  // NSP + MLM: true next pairs and random pairs
  const pairs = [];
  for (const doc of DOCS) for (let i = 0; i < doc.length - 1; i++) pairs.push([doc[i], doc[i + 1], 1]);
  const nTrue = pairs.length;
  for (let k = 0; k < nTrue; k++) {
    const a = SENTENCES[Math.floor(rng() * SENTENCES.length)];
    let b = SENTENCES[Math.floor(rng() * SENTENCES.length)];
    if (b === a) b = SENTENCES[(SENTENCES.indexOf(b) + 3) % SENTENCES.length];
    pairs.push([a, b, 0]);
  }
  for (const [a, b, y] of pairs) {
    const { ids, segs } = encodePair(a, b);
    const { input, targets } = maskTokens(ids, rng);
    ex.push({ ids: input, segs, targets, nsp: y });
  }
  return ex;
}

if (typeof module !== 'undefined') {
  module.exports = { mulberry32, DOCS, SENTENCES, VOCAB, PAD, UNK, CLS, SEP, MASK, tokenizeWord, tokenize, encodePair, TinyBERT, maskTokens, buildExamples, MAXLEN };
}
