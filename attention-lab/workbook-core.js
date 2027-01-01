// Transformer Workbook core: Vaswani et al. (2017), "Attention Is All
// You Need," as a practice engine. One toy model, small enough to work
// by hand, goes through a full encoder layer: queries, keys and values,
// scaled dot-product attention, a second head, the output projection,
// Add and Norm, the feed-forward network, the causal mask, and the
// final softmax. Every answer the page checks is computed here from
// the parameters, so changing a parameter changes the answer key.
// Three built-in problem sets reuse numbers that already exist in this
// branch: the teardown worksheet (cat, sat), the Attention Lab deep
// walkthrough, and the notebook's "the cat sat down" toy.
// Plain JavaScript, no dependencies. Works in the browser and in Node.

// ---------- small linear algebra (same helpers as attention-lab/core.js) ----------
function matmul(A, B) {
  const rows = A.length, inner = B.length, cols = B[0].length;
  const out = [];
  for (let i = 0; i < rows; i++) {
    out.push([]);
    for (let j = 0; j < cols; j++) {
      let s = 0;
      for (let k = 0; k < inner; k++) s += A[i][k] * B[k][j];
      out[i].push(s);
    }
  }
  return out;
}
function transpose(A) {
  return A[0].map(function (_, j) { return A.map(function (row) { return row[j]; }); });
}
function dot(a, b) {
  let s = 0;
  for (let i = 0; i < a.length; i++) s += a[i] * b[i];
  return s;
}
function colOf(A, c) { return A.map(function (row) { return row[c]; }); }

// Softmax of one row. An entry of -Infinity gets weight exactly 0,
// which is how the causal mask removes a future position.
function softmaxRow(row) {
  const finite = row.filter(function (v) { return v !== -Infinity; });
  const m = Math.max.apply(null, finite);
  const exps = row.map(function (v) { return v === -Infinity ? 0 : Math.exp(v - m); });
  const total = exps.reduce(function (a, b) { return a + b; }, 0);
  return exps.map(function (v) { return v / total; });
}

function roundTo(x, d) {
  if (!isFinite(x)) return x;
  const f = Math.pow(10, d);
  const r = Math.round(x * f + (x >= 0 ? 1e-9 : -1e-9)) / f;
  return r === 0 ? 0 : r;
}
function roundVec(v, d) { return v.map(function (x) { return roundTo(x, d); }); }
function roundMat(A, d) { return A.map(function (row) { return roundVec(row, d); }); }
function cleanMat(A) { return roundMat(A, 8); }
function identity(n) {
  return Array.from({ length: n }, function (_, i) {
    return Array.from({ length: n }, function (_, j) { return i === j ? 1 : 0; });
  });
}
function zerosVec(n) { return Array.from({ length: n }, function () { return 0; }); }
function deepCopy(o) { return JSON.parse(JSON.stringify(o)); }

// Sinusoidal positional encoding for one position, dimension d:
// PE(pos, 2i) = sin(pos / 10000^(2i/d)), PE(pos, 2i+1) = cos(...).
// degrees = true reproduces the classic calculator mistake.
function positionalEncoding(pos, d, degrees) {
  const pe = [];
  for (let j = 0; j < d; j++) {
    const i = Math.floor(j / 2);
    let angle = pos / Math.pow(10000, (2 * i) / d);
    if (degrees) angle = angle * Math.PI / 180;
    pe.push(j % 2 === 0 ? Math.sin(angle) : Math.cos(angle));
  }
  return pe;
}

// Layer normalization of one vector with gain 1 and bias 0:
// subtract the mean, divide by the standard deviation. A constant
// vector has standard deviation 0; real layers add a tiny epsilon,
// and the output is treated as zeros here.
function layerNormRow(x) {
  const n = x.length;
  const mean = x.reduce(function (a, b) { return a + b; }, 0) / n;
  const dev = x.map(function (v) { return v - mean; });
  const sumSq = dev.reduce(function (a, v) { return a + v * v; }, 0);
  const std = Math.sqrt(sumSq / n);
  const out = dev.map(function (v) { return std > 1e-9 ? v / std : 0; });
  const sampleStd = n > 1 ? Math.sqrt(sumSq / (n - 1)) : 0;
  return { mean: mean, dev: dev, std: std, out: out, sampleStd: sampleStd };
}

// Seeded random numbers, so a practice round can be replayed.
function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// ---------- problem sets ----------
// Paper-scale numbers for the counting questions. The defaults are the
// base model: d_model = 512, h = 8, d_ff = 2048, N = 6, and the
// English-German vocabulary of about 37,000 tokens.
const PAPER_BASE = { dModel: 512, heads: 8, dFF: 2048, vocab: 37000, layers: 6,
  nShort: 20, nLong: 2000, rawScore: 16, srcLen: 7, tgtLen: 3, maskLen: 5, tieLen: 4, sentLen: 9 };
const PAPER_BIG = { dModel: 1024, heads: 16, dFF: 4096, vocab: 37000, layers: 6 };

// A tiny feed-forward network that computes the absolute value of each
// entry: hidden units copy x and -x, ReLU keeps the positive halves,
// and the contraction adds them back together. No single matrix can do
// that, which is the point of the ReLU.
function absNet(dModel) {
  const I = identity(dModel);
  return {
    W1: I.map(function (row) { return row.concat(row.map(function (v) { return v === 0 ? 0 : -v; })); }),
    b1: zerosVec(2 * dModel),
    W2: I.concat(I),
    b2: zerosVec(dModel)
  };
}

const PRESETS = {
  worksheet: {
    label: 'Worksheet toy',
    note: 'The teardown deck’s cat and sat vectors. The deck prints no weight matrices, so these are the ones the worksheet built to reproduce its numbers.',
    decimals: 2, carry: 'rounded',
    tokens: ['cat', 'sat'],
    X: [[1, 0, 1, 0], [0, 1, 0, 1]],
    heads: [
      { WQ: [[0.5, 0], [0, 0.5], [0.5, 0], [0, 0.5]],
        WK: [[1, 0], [0, 1], [1, 0], [0, 1]],
        WV: [[1, 1], [0, 1], [0, 1], [0, 0]] },
      { WQ: [[0.25, 0.25], [0.25, 0.25], [0.25, 0.25], [0.25, 0.25]],
        WK: [[0.5, 0], [0.5, 0], [0.5, 0], [0.5, 0]],
        WV: [[1, 0], [0, 1], [1, 0], [0, 1]] }
    ],
    WO: [[1, 0, 1, 0], [0, 1, 0, 1], [1, 0, 0, 0], [0, 1, 0, 0]],
    ffn: 'abs',
    decOut: [1, 0, 1, 0], target: 0, focus: 0, pePos: 1
  },
  lab: {
    label: 'Attention Lab toy',
    note: 'The deep walkthrough matrices from attention-lab/core.js on this branch. The feed-forward weights are added by this workbook.',
    decimals: 4, carry: 'exact',
    tokens: ['cat', 'sat'],
    X: [[1, 0, 1, 0], [0, 1, 0, 1]],
    heads: [
      { WQ: [[0.5, 0], [0, 0.5], [0.5, 0], [0, 0.5]],
        WK: [[1, 0], [0, 1], [1, 0], [0, 1]],
        WV: [[1, 0], [0, 1], [1, 0], [0, 1]] },
      { WQ: [[0.5, 0.5], [0.5, 0.5], [0.5, 0.5], [0.5, 0.5]],
        WK: [[0.5, 0], [0.5, 0], [0.5, 0], [0.5, 0]],
        WV: [[0.5, 0], [0, 0.5], [0.5, 0], [0, 0.5]] }
    ],
    WO: [[1, 0, 0.5, 0], [0, 1, 0, 0.5], [0.5, 0, 1, 0], [0, 0.5, 0, 1]],
    ffn: 'abs',
    decOut: [1, 0, 1, 0], target: 0, focus: 0, pePos: 1
  },
  notebook: {
    label: 'Notebook toy',
    note: 'Four tokens and one head, as in attention-is-all-you-need.ipynb. The output projection and feed-forward weights are added by this workbook.',
    decimals: 4, carry: 'exact',
    tokens: ['the', 'cat', 'sat', 'down'],
    X: [[1, 0, 0, 0], [0, 2, 0, 1], [1, 1, 0, 0], [0, 0, 2, 1]],
    heads: [
      { WQ: [[1, 0], [0, 1], [1, 0], [0, 0]],
        WK: [[0, 1], [1, 0], [0, 0], [1, 0]],
        WV: [[1, 0], [0, 1], [1, 1], [0, 1]] }
    ],
    WO: [[1, 0, 1, 0], [0, 1, 0, 1]],
    ffn: 'abs',
    decOut: [0, 1, 0, 0], target: 1, focus: 2, pePos: 2
  }
};

// A full, self-contained configuration for one built-in problem set.
function presetConfig(name) {
  const p = PRESETS[name] || PRESETS.worksheet;
  const dModel = p.X[0].length;
  const net = absNet(dModel);
  return deepCopy({
    preset: PRESETS[name] ? name : 'worksheet', seed: 1,
    decimals: p.decimals, carry: p.carry,
    tokens: p.tokens, X: p.X, heads: p.heads, WO: p.WO,
    W1: net.W1, b1: net.b1, W2: net.W2, b2: net.b2,
    decOut: p.decOut, target: p.target, focus: p.focus, pePos: p.pePos,
    paper: PAPER_BASE
  });
}

function shapeOf(cfg) {
  return { T: cfg.tokens.length, dModel: cfg.X[0].length, h: cfg.heads.length,
    dK: cfg.heads[0].WQ[0].length, dFF: cfg.W1[0].length };
}

// Returns a list of plain-language problems; an empty list means the
// configuration is usable.
function validateConfig(cfg) {
  const problems = [];
  const isMat = function (A, r, c) {
    return Array.isArray(A) && A.length === r && A.every(function (row) {
      return Array.isArray(row) && row.length === c && row.every(function (v) { return typeof v === 'number' && isFinite(v); });
    });
  };
  const isVec = function (v, n) {
    return Array.isArray(v) && v.length === n && v.every(function (x) { return typeof x === 'number' && isFinite(x); });
  };
  try {
    if (!cfg || !Array.isArray(cfg.tokens) || cfg.tokens.length < 2 || cfg.tokens.length > 4) return ['Use two to four tokens.'];
    const T = cfg.tokens.length;
    if (cfg.tokens.some(function (t) { return typeof t !== 'string' || !t.trim(); })) problems.push('Give every token a name.');
    if (!Array.isArray(cfg.X) || !cfg.X.length || !Array.isArray(cfg.X[0])) return ['The token vectors are missing.'];
    const dModel = cfg.X[0].length;
    if (dModel < 2 || dModel % 2 !== 0) problems.push('d_model must be an even number, 2 or more.');
    if (!isMat(cfg.X, T, dModel)) problems.push('Every token vector needs ' + dModel + ' numbers.');
    if (!Array.isArray(cfg.heads) || cfg.heads.length < 1 || cfg.heads.length > 2) return ['Use one or two heads.'];
    const dK = cfg.heads[0].WQ && cfg.heads[0].WQ[0] ? cfg.heads[0].WQ[0].length : 0;
    cfg.heads.forEach(function (hd, i) {
      ['WQ', 'WK', 'WV'].forEach(function (k) {
        if (!isMat(hd[k], dModel, dK)) problems.push('Head ' + (i + 1) + ' ' + k + ' must be ' + dModel + ' by ' + dK + ' numbers.');
      });
    });
    if (!isMat(cfg.WO, cfg.heads.length * dK, dModel)) problems.push('W^O must be ' + (cfg.heads.length * dK) + ' by ' + dModel + ' numbers.');
    const dFF = cfg.W1 && cfg.W1[0] ? cfg.W1[0].length : 0;
    if (!isMat(cfg.W1, dModel, dFF)) problems.push('W_1 must be ' + dModel + ' rows of numbers.');
    if (!isVec(cfg.b1, dFF)) problems.push('b_1 needs ' + dFF + ' numbers.');
    if (!isMat(cfg.W2, dFF, dModel)) problems.push('W_2 must be ' + dFF + ' by ' + dModel + ' numbers.');
    if (!isVec(cfg.b2, dModel)) problems.push('b_2 needs ' + dModel + ' numbers.');
    if (!isVec(cfg.decOut, dModel)) problems.push('The decoder output needs ' + dModel + ' numbers.');
    if (!(cfg.target >= 0 && cfg.target < T)) problems.push('Pick a target token.');
    if (!(cfg.focus === 'all' || (cfg.focus >= 0 && cfg.focus < T))) problems.push('Pick which token asks.');
    if (!(cfg.decimals >= 2 && cfg.decimals <= 4)) problems.push('Round to 2, 3, or 4 decimals.');
    if (!(Number.isInteger(cfg.pePos) && cfg.pePos >= 0 && cfg.pePos <= 50)) problems.push('The position must be a whole number from 0 to 50.');
    const P = cfg.paper || {};
    ['dModel', 'heads', 'dFF', 'vocab', 'layers', 'nShort', 'nLong', 'rawScore', 'srcLen', 'tgtLen', 'maskLen', 'tieLen', 'sentLen'].forEach(function (k) {
      if (!(Number.isInteger(P[k]) && P[k] >= 1)) problems.push('Paper-scale value "' + k + '" must be a whole number, 1 or more.');
    });
    if (Number.isInteger(P.dModel) && Number.isInteger(P.heads) && P.dModel % P.heads !== 0) {
      problems.push('Paper-scale d_model must divide evenly by the number of heads.');
    }
    if (P.tieLen < 2 || P.maskLen < 2 || P.nShort < 2 || P.nLong < 2) problems.push('Sequence lengths must be 2 or more.');
  } catch (e) {
    problems.push('The parameters could not be read.');
  }
  return problems;
}

// ---------- the forward pass ----------
// One pass through the toy, either carrying the rounded numbers a
// person writes down from step to step (rounded = true, the way the
// deck works), or carrying full precision (rounded = false, the way
// the notebook and the Attention Lab work). The page accepts an answer
// that matches either pass.
function chain(cfg, rounded) {
  const d = cfg.decimals, p1 = d + 1, P3 = Math.max(d, 3);
  const carryM = function (A, p) { return rounded ? roundMat(A, p) : A; };
  const carryV = function (v, p) { return rounded ? roundVec(v, p) : v; };
  const X = cfg.X;
  const dK = cfg.heads[0].WQ[0].length, root = Math.sqrt(dK);
  const mask = function (A) {
    return A.map(function (row, i) { return row.map(function (v, j) { return j > i ? -Infinity : v; }); });
  };
  const addBias = function (A, b) {
    return A.map(function (row) { return row.map(function (v, j) { return v + b[j]; }); });
  };

  const heads = cfg.heads.map(function (hd) {
    const Q = cleanMat(matmul(X, hd.WQ));          // what each token is looking for
    const K = cleanMat(matmul(X, hd.WK));          // what each token advertises
    const V = cleanMat(matmul(X, hd.WV));          // what each token hands over
    const S = cleanMat(matmul(Q, transpose(K)));   // raw scores Q K^T
    const Ss = S.map(function (row) { return row.map(function (v) { return v / root; }); });
    const A = carryM(Ss, d).map(softmaxRow);       // attention weights
    const O = matmul(carryM(A, d), V);             // weighted sum of values
    const Araw = S.map(softmaxRow);                // weights with the scaling skipped
    const SsM = mask(carryM(Ss, d));               // causal mask on the scaled scores
    const AM = SsM.map(softmaxRow);
    const OM = matmul(carryM(AM, d), V);
    return { Q: Q, K: K, V: V, S: S, Ss: Ss, A: A, O: O, Araw: Araw, SsM: SsM, AM: AM, OM: OM };
  });

  const concat = X.map(function (_, i) {
    return heads.reduce(function (acc, hh) { return acc.concat(carryV(hh.O[i], d)); }, []);
  });
  const mha = matmul(concat, cfg.WO);
  const mhaC = carryM(mha, d);
  const add1 = X.map(function (row, i) { return row.map(function (v, j) { return v + mhaC[i][j]; }); });
  const ln1 = carryM(add1, d).map(layerNormRow);
  const norm1 = ln1.map(function (o) { return o.out; });
  const norm1C = carryM(norm1, p1);
  const hidPre = addBias(matmul(norm1C, cfg.W1), cfg.b1);
  const hidRelu = carryM(hidPre, p1).map(function (row) { return row.map(function (v) { return v > 0 ? v : 0; }); });
  const ffn = addBias(matmul(carryM(hidRelu, p1), cfg.W2), cfg.b2);
  const ffnC = carryM(ffn, p1);
  const add2 = norm1C.map(function (row, i) { return row.map(function (v, j) { return v + ffnC[i][j]; }); });
  const ln2 = carryM(add2, p1).map(layerNormRow);
  const norm2 = ln2.map(function (o) { return o.out; });

  // Output layer with tied weights: a token's logit is the decoder
  // output dotted with that token's embedding.
  const logits = X.map(function (row) { return roundTo(dot(row, cfg.decOut), 8); });
  const probs = softmaxRow(logits);
  const losses = probs.map(function (p) {
    const shown = rounded ? roundTo(p, P3) : p;
    return -Math.log(shown > 0 ? shown : p);
  });

  return { heads: heads, concat: concat, mha: mha, add1: add1, ln1: ln1, norm1: norm1,
    hidPre: hidPre, hidRelu: hidRelu, ffn: ffn, add2: add2, ln2: ln2, norm2: norm2,
    logits: logits, probs: probs, losses: losses };
}

function solve(cfg) {
  const roundedMain = cfg.carry !== 'exact';
  const s = shapeOf(cfg);
  return {
    main: chain(cfg, roundedMain), other: chain(cfg, !roundedMain),
    tol: Math.max(2 * Math.pow(10, -cfg.decimals), 0.0005),
    T: s.T, dModel: s.dModel, h: s.h, dK: s.dK, dFF: s.dFF, root: Math.sqrt(s.dK),
    pe0: positionalEncoding(0, s.dModel), peP: positionalEncoding(cfg.pePos, s.dModel),
    peDeg: positionalEncoding(cfg.pePos, s.dModel, true)
  };
}

// ---------- random practice sets ----------
const WORDS = ['the', 'cat', 'sat', 'down', 'dog', 'bit', 'man', 'on', 'mat', 'she', 'ran', 'home'];
const PAPER_SHAPES = [
  { dModel: 512, heads: 8, dFF: 2048 }, { dModel: 1024, heads: 16, dFF: 4096 },
  { dModel: 768, heads: 12, dFF: 3072 }, { dModel: 256, heads: 4, dFF: 1024 }
];

// True when a random set is pleasant to work by hand: scores stay
// small, no vector is constant (so every standard deviation is
// positive), and no probability is vanishingly small.
function isNice(cfg) {
  const m = chain(cfg, true);
  const rowsDistinct = cfg.X.every(function (a, i) {
    return a.some(function (v) { return v !== 0; }) && cfg.X.every(function (b, j) {
      return i === j || a.some(function (v, k) { return v !== b[k]; });
    });
  });
  if (!rowsDistinct) return false;
  for (let hIdx = 0; hIdx < m.heads.length; hIdx++) {
    const hd = m.heads[hIdx];
    if (hd.S.some(function (row) { return row.some(function (v) { return Math.abs(v) > 4; }); })) return false;
    if (hd.Q.every(function (row) { return row.every(function (v) { return v === 0; }); })) return false;
    if (hd.K.every(function (row) { return row.every(function (v) { return v === 0; }); })) return false;
    if (hd.V.some(function (row) { return row.every(function (v) { return v === 0; }); })) return false;
  }
  if (m.ln1.some(function (o) { return o.std < 0.3; }) || m.ln2.some(function (o) { return o.std < 0.3; })) return false;
  if (m.mha.some(function (row) { return row.some(function (v) { return Math.abs(v) > 9; }); })) return false;
  if (m.probs.some(function (p) { return p < 0.02; })) return false;
  if (m.hidPre.every(function (row) { return row.every(function (v) { return v >= 0; }); })) return false;
  return true;
}

// A fresh practice set of a given shape. The same seed and shape
// always give the same numbers.
function makeRandom(seed, shape) {
  const T = shape.T, dModel = shape.dModel, h = shape.h, dK = shape.dK, dFF = shape.dFF;
  let cfg = null;
  for (let attempt = 0; attempt < 600; attempt++) {
    const rnd = mulberry32((seed * 7919 + attempt * 104729 + 13) >>> 0);
    const pick = function (pool) { return pool[Math.floor(rnd() * pool.length)]; };
    const mat = function (r, c, pool) {
      return Array.from({ length: r }, function () { return Array.from({ length: c }, function () { return pick(pool); }); });
    };
    const words = WORDS.slice();
    for (let i = words.length - 1; i > 0; i--) {
      const j = Math.floor(rnd() * (i + 1));
      const tmp = words[i]; words[i] = words[j]; words[j] = tmp;
    }
    const shapeP = pick(PAPER_SHAPES);
    cfg = {
      preset: 'random', seed: seed, decimals: 2, carry: 'rounded',
      tokens: words.slice(0, T),
      X: mat(T, dModel, [0, 0, 1, 1, 1, 2]),
      heads: Array.from({ length: h }, function () {
        return { WQ: mat(dModel, dK, [0, 0, 0, 1, 1, 0.5, -1]),
          WK: mat(dModel, dK, [0, 0, 0, 1, 1, 0.5, -1]),
          WV: mat(dModel, dK, [0, 0, 1, 1, 2, -1]) };
      }),
      WO: mat(h * dK, dModel, [0, 0, 1, 1, -1]),
      W1: mat(dModel, dFF, [0, 0, 0, 1, -1]), b1: Array.from({ length: dFF }, function () { return pick([0, 0, 0, 0, 1, -1]); }),
      W2: mat(dFF, dModel, [0, 0, 0, 1, -1]), b2: zerosVec(dModel),
      decOut: Array.from({ length: dModel }, function () { return pick([0, 1, 1, 2, -1]); }),
      target: Math.floor(rnd() * T), focus: Math.floor(rnd() * T), pePos: 1 + Math.floor(rnd() * 5),
      paper: { dModel: shapeP.dModel, heads: shapeP.heads, dFF: shapeP.dFF,
        vocab: pick([37000, 32000, 30000, 50000]), layers: pick([6, 6, 12]),
        nShort: pick([10, 20, 40, 50]), nLong: pick([1000, 2000, 4000]), rawScore: pick([8, 16, 24, 40]),
        srcLen: 5 + Math.floor(rnd() * 5), tgtLen: 2 + Math.floor(rnd() * 3), maskLen: 4 + Math.floor(rnd() * 4),
        tieLen: pick([3, 4, 5, 8, 10]), sentLen: 6 + Math.floor(rnd() * 7) }
    };
    if (isNice(cfg)) return cfg;
  }
  return cfg;
}

// ---------- reading what a person types ----------
// Accepts a number or a small expression: 2/sqrt(2), exp(1.41)/5.1,
// e^0, -ln(0.88), 1/3, 18,944,000, -inf. No eval; a hand-written parser.
function evalExpr(input) {
  let s = String(input == null ? '' : input).trim().toLowerCase();
  if (/[\d.]\s+[\d.]/.test(s)) return { ok: false, error: 'Put one number in each box.' };
  s = s.replace(/[\u2212\u2013\u2014]/g, '-').replace(/[\u00d7\u00b7]/g, '*').replace(/\u00f7/g, '/')
    .replace(/\s+/g, '').replace(/%$/, '');
  s = s.replace(/(\d),(?=\d{3}(?!\d))/g, '$1');
  if (s === '') return { ok: false, error: 'Type a number.' };
  let pos = 0;
  const FUNCS = { exp: Math.exp, sqrt: Math.sqrt, ln: Math.log, log10: function (v) { return Math.log(v) / Math.LN10; },
    sin: Math.sin, cos: Math.cos, abs: Math.abs };
  const CONSTS = { pi: Math.PI, e: Math.E, inf: Infinity, infinity: Infinity };
  function fail(msg) { throw new Error(msg); }
  function primary() {
    const ch = s[pos];
    if (ch === '(') {
      pos++;
      const v = expr();
      if (s[pos] !== ')') fail('Close the bracket.');
      pos++;
      return v;
    }
    if (ch === '\u221a') { pos++; return Math.sqrt(primary()); }
    if (ch === '\u221e') { pos++; return Infinity; }
    const rest = s.slice(pos);
    const num = /^(?:\d+\.?\d*|\.\d+)(?:e[+-]?\d+)?/.exec(rest);
    if (num) { pos += num[0].length; return parseFloat(num[0]); }
    const id = /^[a-z][a-z0-9]*/.exec(rest);
    if (id) {
      pos += id[0].length;
      const name = id[0];
      if (name === 'log') fail('Use ln for the natural log, or log10.');
      if (FUNCS[name]) {
        if (s[pos] !== '(') fail('Write ' + name + '(...) with brackets.');
        pos++;
        const v = expr();
        if (s[pos] !== ')') fail('Close the bracket.');
        pos++;
        return FUNCS[name](v);
      }
      if (Object.prototype.hasOwnProperty.call(CONSTS, name)) return CONSTS[name];
      fail('“' + name + '” is not a number or a known function.');
    }
    fail('That is not a number.');
  }
  function power() {
    const base = primary();
    if (s[pos] === '^') { pos++; return Math.pow(base, unary()); }
    return base;
  }
  function unary() {
    if (s[pos] === '-') { pos++; return -unary(); }
    if (s[pos] === '+') { pos++; return unary(); }
    return power();
  }
  function term() {
    let v = unary();
    while (s[pos] === '*' || s[pos] === '/') {
      const op = s[pos++];
      const r = unary();
      v = op === '*' ? v * r : v / r;
    }
    return v;
  }
  function expr() {
    let v = term();
    while (s[pos] === '+' || s[pos] === '-') {
      const op = s[pos++];
      const r = term();
      v = op === '+' ? v + r : v - r;
    }
    return v;
  }
  try {
    const value = expr();
    if (pos !== s.length) fail('That is not a number.');
    if (value !== value) fail('That does not work out to a number.');
    return { ok: true, value: value };
  } catch (e) {
    return { ok: false, error: e.message };
  }
}

// ---------- formatting ----------
function fx(x) {           // an exact value, with no padding zeros
  if (x === -Infinity) return '\u2212\u221e';
  if (x === Infinity) return '\u221e';
  const r = roundTo(x, 4);
  let s = String(r);
  if (s.indexOf('e') !== -1) s = r.toFixed(4).replace(/\.?0+$/, '');
  return s.replace('-', '\u2212');
}
function fr(x, p) {        // a rounded value, always p decimals
  if (x === -Infinity) return '\u2212\u221e';
  if (x === Infinity) return '\u221e';
  return roundTo(x, p).toFixed(p).replace('-', '\u2212');
}
function intStr(n) { return String(Math.round(n)).replace(/\B(?=(\d{3})+(?!\d))/g, ','); }
function vecStr(v, f) { return '[' + v.map(f).join(', ') + ']'; }
function fmtValue(task, v) {
  if (task.fmt === 'int') return intStr(v);
  if (task.fmt === 'exact') return fx(v);
  return fr(v, task.prec);
}

// ---------- checking ----------
function closeTo(a, b, tol) {
  if (b === -Infinity || b === Infinity) return a === b;
  if (!isFinite(a)) return false;
  return Math.abs(a - b) <= tol + 1e-12;
}

// Grades the editable cells of a grid task. strings holds what the
// person typed, row by row over the editable rows. Returns one flag per
// cell (true, false, or null for an empty cell), the parsed numbers as
// rows, and whether the whole task is right.
function checkGrid(task, strings) {
  const cells = [], rowsOut = [];
  let k = 0, empty = 0, right = 0, unread = 0, firstError = '';
  task.editRows.forEach(function (r) {
    const rowVals = [];
    task.expected[r].forEach(function (want, c) {
      const raw = strings && strings[k] != null ? String(strings[k]) : '';
      let flag = null, val = null;
      if (raw.trim() === '') {
        empty++;
      } else {
        const got = evalExpr(raw);
        if (!got.ok) {
          flag = false; unread++;
          if (!firstError) firstError = got.error;
        } else {
          val = got.value;
          flag = closeTo(val, want, task.tol) || (task.alt ? closeTo(val, task.alt[r][c], task.tol) : false);
          if (flag) right++;
        }
      }
      cells.push(flag); rowVals.push(val); k++;
    });
    rowsOut.push(rowVals);
  });
  return { cells: cells, rows: rowsOut, total: k, right: right, empty: empty, unread: unread,
    error: firstError, ok: right === k };
}

// ---------- the fifteen steps ----------
// Builds every step, task, hint and note for one configuration. All
// numbers come from solve(cfg); nothing is typed in by hand.
function buildSteps(cfg) {
  const sol = solve(cfg);
  const M = sol.main, ALT = sol.other;
  const d = cfg.decimals, p1 = d + 1, P3 = Math.max(d, 3);
  const tol = sol.tol, TOL_EXACT = 0.006, TOL_PE = Math.max(2 * Math.pow(10, -P3), 0.0005);
  const T = sol.T, dModel = sol.dModel, h = sol.h, dK = sol.dK, dFF = sol.dFF, root = sol.root;
  const esc = function (s) {
    return String(s).replace(/&/g, '&amp;').replace(/</g, '&lt;').replace(/>/g, '&gt;').replace(/"/g, '&quot;');
  };
  const tk = cfg.tokens.map(esc);
  const rows = cfg.focus === 'all' ? tk.map(function (_, i) { return i; }) : [Math.min(cfg.focus, T - 1)];
  const f0 = rows[0];
  const everyone = rows.length === T;
  const who = everyone ? 'every token' : tk[f0];
  const fd = function (v) { return fr(v, d); };
  const f1 = function (v) { return fr(v, p1); };
  const f3 = function (v) { return fr(v, P3); };
  const dimsL = function (n) { return Array.from({ length: n }, function (_, i) { return String(i + 1); }); };
  const P = cfg.paper, D = P.dModel, H = P.heads, F = P.dFF, Vc = P.vocab, N = P.layers, pdK = D / H;
  const WQ = 'W<sup>Q</sup>', WK = 'W<sup>K</sup>', WV = 'W<sup>V</sup>', WO = 'W<sup>O</sup>';
  const W1 = 'W<sub>1</sub>', W2 = 'W<sub>2</sub>', B1 = 'b<sub>1</sub>', B2 = 'b<sub>2</sub>';
  const exactNote = cfg.carry === 'exact'
    ? ' This set carries full precision between steps, so a last digit can differ from hand arithmetic.' : '';

  const arith = function (lines) { return '<span class="arith">' + lines.join('<br>') + '</span>'; };
  const dotTerms = function (a, b, fa, fb) {
    return a.map(function (x, i) { return '(' + fa(x) + ' \u00d7 ' + fb(b[i]) + ')'; }).join(' + ');
  };
  const rowsStr = function (A, rws, f) {
    return rws.map(function (i) { return tk[i] + ' ' + vecStr(A[i], f); }).join('; ');
  };
  const sameRows = function (A, B, rws, t) {
    return rws.every(function (i) { return A[i].every(function (v, c) { return closeTo(v, B[i][c], t); }); });
  };
  // user: parsed rows for the editable rows, in order.
  const userMatches = function (user, A, rws, t) {
    return rws.every(function (i, n) {
      return A[i].every(function (v, c) { return user[n][c] !== null && closeTo(user[n][c], v, t); });
    });
  };

  const gridTask = function (id, prompt, o) {
    const t = { id: id, kind: 'grid', prompt: prompt, rowLabels: [''], colLabels: null, corner: '',
      expected: [[0]], alt: null, editRows: null, fmt: 'fixed', prec: d, tol: tol, hints: [], diagnose: null, note: '', after: '' };
    for (const k in o) t[k] = o[k];
    if (!t.editRows) t.editRows = t.expected.map(function (_, i) { return i; });
    return t;
  };
  const numTask = function (id, prompt, value, o) {
    const base = { rowLabels: [''], expected: [[value]], fmt: 'int', tol: 0.01 };
    for (const k in o) base[k] = o[k];
    return gridTask(id, prompt, base);
  };
  const choiceTask = function (id, prompt, options, answer, explain, hints) {
    return { id: id, kind: 'choice', prompt: prompt, options: options, answer: answer, explain: explain || '', hints: hints || [] };
  };
  const flashTask = function (id, prompt, answer, ref) {
    return { id: id, kind: 'flash', prompt: prompt, answer: answer, ref: ref || '', hints: [] };
  };
  const counter = function (n) {
    let k = 0;
    return function () { k++; return n + '.' + k; };
  };
  const given = function (name, kind, values, o) {
    const g = { name: name, kind: kind, values: values, rowLabels: null, colLabels: null, fmt: 'exact', prec: d, sub: '' };
    for (const k in o) g[k] = o[k];
    return g;
  };
  const COLOR_OPTIONS = ['Navy: a learned parameter', 'Orange: a temporary activation', 'Grey: a fixed operation'];

  // The four moves of one head, for the asking token or tokens.
  const attentionTasks = function (next, hs, ho) {
    const i = f0;
    const ssC = roundVec(hs.Ss[i], d);
    const exps = ssC.map(function (v) { return Math.exp(v); });
    const total = exps.reduce(function (a, b) { return a + b; }, 0);
    const aC = roundVec(hs.A[i], d);
    const scaledDiffers = !sameRows(hs.S, hs.Ss, rows, 1e-9);
    const rawDiffers = !sameRows(hs.Araw, hs.A, rows, tol);
    return [
      gridTask(next(), 'Score: dot the query of ' + who + ' with every key.', {
        rowLabels: tk, colLabels: tk, corner: 'asks / looks at', expected: hs.S, editRows: rows, fmt: 'exact', tol: TOL_EXACT,
        hints: [
          'Each score is a dot product: the asking token’s query times one token’s key, entry by entry, then added.',
          'For ' + tk[i] + ', with query ' + vecStr(hs.Q[i], fx) + ':' + arith(tk.map(function (n, j) {
            return tk[i] + ' \u2192 ' + n + ': ' + dotTerms(hs.Q[i], hs.K[j], fx, fx) + ' = ' + fx(hs.S[i][j]);
          })),
          'Worked answer: ' + rowsStr(hs.S, rows, fx) + '.'
        ]
      }),
      gridTask(next(), 'Scale: divide each score by \u221ad<sub>k</sub> = \u221a' + dK + ' \u2248 ' + fr(root, 3) + '.', {
        rowLabels: tk, colLabels: tk, corner: 'asks / looks at', expected: hs.Ss, editRows: rows,
        hints: [
          'Divide every raw score by the same number, \u221ad<sub>k</sub>. Here d<sub>k</sub> = ' + dK + '.',
          'For ' + tk[i] + ':' + arith(tk.map(function (n, j) {
            return tk[i] + ' \u2192 ' + n + ': ' + fx(hs.S[i][j]) + ' / ' + fr(root, 3) + ' = ' + fd(hs.Ss[i][j]);
          })),
          'Worked answer: ' + rowsStr(hs.Ss, rows, fd) + '.'
        ],
        diagnose: function (user) {
          if (scaledDiffers && userMatches(user, hs.S, rows, TOL_EXACT)) {
            return 'Those are the raw scores. Divide each one by \u221ad<sub>k</sub> \u2248 ' + fr(root, 3) + '.';
          }
          return null;
        }
      }),
      gridTask(next(), 'Softmax: raise e to each scaled score, then divide by the row total.', {
        rowLabels: tk, colLabels: tk, corner: 'asks / looks at', expected: hs.A, alt: ho.A, editRows: rows,
        hints: [
          'Softmax turns a row of scores into weights that are positive and sum to 1. Exponentiate each score, add the results, then divide each one by that total.',
          'For ' + tk[i] + ':' + arith(tk.map(function (n, j) {
            return 'e^' + fd(ssC[j]) + ' = ' + fr(exps[j], 3);
          }).concat(['total = ' + fr(total, 3)]).concat(tk.map(function (n, j) {
            return tk[i] + ' \u2192 ' + n + ': ' + fr(exps[j], 3) + ' / ' + fr(total, 3) + ' = ' + fd(exps[j] / total);
          }))) + exactNote,
          'Worked answer: ' + rowsStr(hs.A, rows, fd) + '.'
        ],
        diagnose: function (user) {
          if (rawDiffers && userMatches(user, hs.Araw, rows, tol)) {
            return 'That is the softmax of the unscaled scores. Use the scaled scores from the task above.';
          }
          for (let n = 0; n < user.length; n++) {
            if (user[n].every(function (v) { return v !== null && isFinite(v); })) {
              const sum = user[n].reduce(function (a, b) { return a + b; }, 0);
              if (Math.abs(sum - 1) > 0.03) {
                return 'Each row of weights must sum to 1. The row for ' + tk[rows[n]] + ' sums to ' + fr(sum, 2) + '.';
              }
            }
          }
          return null;
        }
      }),
      gridTask(next(), 'Weighted sum: multiply each value vector by its weight, then add.', {
        rowLabels: tk, colLabels: dimsL(dK), corner: 'output of', expected: hs.O, alt: ho.O, editRows: rows,
        hints: [
          'The output for a token is a blend of every value vector. Its attention weights say how much of each to take.',
          'For ' + tk[i] + ': ' + tk.map(function (n, j) { return fd(aC[j]) + ' \u00d7 ' + vecStr(hs.V[j], fx); }).join(' + ') +
            arith(hs.O[i].map(function (v, c) {
              return 'slot ' + (c + 1) + ': ' + dotTerms(aC, colOf(hs.V, c), fd, fx) + ' = ' + fd(dot(aC, colOf(hs.V, c)));
            })) + exactNote,
          'Worked answer: ' + rowsStr(hs.O, rows, fd) + '.'
        ]
      })
    ];
  };

  const steps = [];

  // ----- Step 1 -----
  (function () {
    const next = counter(1), n = P.nShort;
    const measures = ['Complexity per layer', 'Sequential operations', 'Maximum path length'];
    steps.push({
      num: 1, title: 'Why drop recurrence',
      point: 'Recurrent networks read tokens one after another, which blocks parallel training and stretches the path between distant words. The Transformer removes both limits.',
      refs: 'Deck p. 1 and 19. Paper sections 1, 2, and 4.',
      idea: [
        'A recurrent network computes each hidden state from the previous hidden state and the current token. A step cannot start until the one before it finishes, so the hardware cannot work on all positions at once.',
        'Self-attention connects every pair of positions in a single step. The paper compares layer types on three measures (Paper 4, Table 1). Here n is the sequence length and d is the vector size.',
        '<table class="ref"><thead><tr><th>Layer type</th><th>Complexity per layer</th><th>Sequential operations</th><th>Maximum path length</th></tr></thead>' +
          '<tbody><tr><th scope="row">Self-attention</th><td>O(n\u00b2 \u00b7 d)</td><td>O(1)</td><td>O(1)</td></tr>' +
          '<tr><th scope="row">Recurrent</th><td>O(n \u00b7 d\u00b2)</td><td>O(n)</td><td>O(n)</td></tr></tbody></table>'
      ],
      analogy: 'A recurrent network is the telephone game: each player hears only the previous player, so the first message degrades by the last. Self-attention is a round table: everyone hears everyone directly, and all the conversations happen at once.',
      start: [],
      tasks: [
        gridTask(next(), 'A sentence has ' + n + ' words. How many recurrent steps separate word 1 from word ' + n + '? How many self-attention steps?', {
          rowLabels: ['steps'], colLabels: ['recurrent', 'self-attention'], expected: [[n - 1, 1]], fmt: 'int', tol: 0.01,
          hints: ['Count the hand-offs. Each recurrent step passes information forward by one position.',
            'Word 1 to word ' + n + ' takes ' + n + ' \u2212 1 hand-offs. Self-attention scores every pair of words directly.',
            'Worked answer: ' + (n - 1) + ' recurrent steps and 1 self-attention step.']
        }),
        choiceTask(next(), 'Which Table 1 measure explains faster training?', measures, 1,
          'O(1) sequential operations means every position computes at the same time.',
          ['Training speed on a GPU depends on how much work can run at once.', 'One measure counts how many operations must wait for an earlier one.']),
        choiceTask(next(), 'Which measure explains easier learning of long-range dependencies?', measures, 2,
          'With a path length of O(1), a distant word is one step away.',
          ['Think about how far a signal travels between two distant words.', 'One measure counts the hops between any two positions.']),
        choiceTask(next(), 'What does self-attention pay for its O(1) path length?',
          ['A cost that grows with n\u00b2, because it scores every pair of positions', 'A cost that grows with d\u00b3', 'More sequential operations', 'Nothing'], 0,
          'The n\u00b2 term in complexity per layer is the price.',
          ['Look at the complexity column of the table.', 'Compare how n appears in the two rows.']),
        choiceTask(next(), 'Relating all positions in a constant number of operations has one side effect the paper names (Paper 2). Which component counteracts it?',
          ['Positional encoding', 'Multi-head attention', 'Layer normalization', 'The causal mask'], 1,
          'Averaging attention-weighted positions reduces effective resolution. Multi-head attention counteracts that.',
          ['The side effect comes from averaging many positions into one vector.', 'The fix runs several attention functions side by side.'])
      ],
      takeaway: 'Self-attention buys parallel training and one-step paths, and pays for them with an n\u00b2 cost.',
      notes: [
        { label: 'Source', html: 'The paper’s first-page note credits Jakob Uszkoreit with proposing to replace recurrence with self-attention (<a href="https://arxiv.org/abs/1706.03762">Vaswani et al. 2017</a>). The recurrent baseline is the LSTM (Hochreiter and Schmidhuber 1997) in an encoder-decoder arrangement (Sutskever et al. 2014). In translation, attention began as an add-on to recurrent models (Bahdanau et al. 2015).' },
        { label: 'Confidence', html: 'High for Table 1 and the paper’s motivation. Medium for the three earlier citations, which come from the paper’s reference list.' }
      ]
    });
  })();

  // ----- Step 2 -----
  (function () {
    const next = counter(2);
    steps.push({
      num: 2, title: 'The blueprint',
      point: 'The model is two stacks of layers: an encoder that reads the source and a decoder that writes the output one token at a time.',
      refs: 'Deck p. 2. Paper sections 3 and 3.1, Figure 1.',
      idea: [
        'Each encoder layer has two sub-layers: multi-head self-attention, then a position-wise feed-forward network. Each decoder layer has three: masked self-attention, attention over the encoder’s output, then feed-forward (Paper 3.1). The paper stacks six of each.',
        'Every sub-layer is wrapped the same way: its output is LayerNorm(x + Sublayer(x)). To make that addition possible, every sub-layer and both embedding layers produce vectors of size d<sub>model</sub>.',
        'The layers share one design but not one set of weights. Every layer has its own learned matrices.'
      ],
      analogy: 'The encoder is a reader who annotates the source sentence in several passes, each pass adding context. The decoder is a writer who drafts one word at a time, rereading the draft and glancing at the reader’s notes before each word.',
      start: [],
      tasks: [
        gridTask(next(), 'How many sub-layers does one encoder layer have? One decoder layer?', {
          rowLabels: ['sub-layers'], colLabels: ['encoder layer', 'decoder layer'], expected: [[2, 3]], fmt: 'int', tol: 0.01,
          hints: ['Each encoder layer pairs one attention sub-layer with one feed-forward sub-layer.',
            'The decoder adds one more attention sub-layer, the one that reads the encoder’s output.',
            'Worked answer: 2 and 3.']
        }),
        numTask(next(), 'This model has ' + N + ' encoder layers and ' + N + ' decoder layers. How many attention blocks does it contain?', 3 * N, {
          hints: ['Count the attention blocks in one layer of each kind first.',
            'An encoder layer has 1 and a decoder layer has 2, so ' + N + ' \u00d7 1 + ' + N + ' \u00d7 2.',
            'Worked answer: ' + (3 * N) + '.']
        }),
        choiceTask(next(), 'Why must every sub-layer output exactly d<sub>model</sub> numbers per token?',
          ['So the residual addition x + Sublayer(x) lines up', 'So softmax sums to 1', 'So the vocabulary fits', 'So the mask is square'], 0,
          'You can only add two vectors of the same size.',
          ['Look at the formula that wraps every sub-layer.', 'The formula adds the sub-layer’s input to its output.']),
        choiceTask(next(), 'Which box on deck p. 2 has no learned weights in the paper?',
          ['Input embedding', 'Positional encoding', 'Feed forward', 'Linear'], 1,
          'The paper’s positional encoding is a fixed formula. Softmax is fixed too.',
          ['Three of these are navy in the deck’s color code.', 'One is computed from sines and cosines.'])
      ],
      takeaway: 'Two stacks, a handful of repeated sub-layers, and one vector size that lets them all connect.',
      notes: [
        { label: 'Source', html: 'The encoder-decoder layout predates this paper, which cites Cho et al. (2014), Bahdanau et al. (2015), and Sutskever et al. (2014) for it. Generating each token from the previously generated ones follows Graves (2013).' },
        { label: 'Confidence', html: 'High. Checked against Paper 3 and 3.1.' }
      ]
    });
  })();

  // ----- Step 3 -----
  (function () {
    const next = counter(3), L = P.sentLen, table = Vc * D;
    steps.push({
      num: 3, title: 'Embeddings',
      point: 'An embedding is a table lookup: each token ID selects one learned row of numbers.',
      refs: 'Deck p. 3. Paper sections 3.4 and 5.1.',
      idea: [
        'The embedding table is learned and permanent (navy). The input matrix is a temporary stack of looked-up rows, one per token in this sentence (orange).',
        'Tokens are subword pieces produced by byte-pair encoding, not whole words (Paper 5.1). A rare word can span several rows.',
        'One weight matrix does three jobs: the encoder’s input embedding, the decoder’s input embedding, and the final layer before softmax (Paper 3.4). The paper also multiplies the embedding values by \u221ad<sub>model</sub> before adding positions.'
      ],
      analogy: 'The table is a coat check. The token ID is the ticket number, and the attendant returns the same coat every time. Training changes the coats, never the ticket numbers.',
      start: [],
      tasks: [
        numTask(next(), 'How many learned numbers does a ' + intStr(Vc) + ' by ' + D + ' embedding table hold?', table, {
          hints: ['One row per token and one column per dimension.', intStr(Vc) + ' \u00d7 ' + D + '.', 'Worked answer: ' + intStr(table) + '.']
        }),
        gridTask(next(), 'A sentence has ' + L + ' tokens. What shape is its input matrix?', {
          rowLabels: ['input matrix'], colLabels: ['rows', 'columns'], expected: [[L, D]], fmt: 'int', tol: 0.01,
          hints: ['Each token contributes one looked-up row.', 'Each row has d<sub>model</sub> = ' + D + ' numbers.', 'Worked answer: ' + L + ' by ' + D + '.']
        }),
        choiceTask(next(), 'Which color is that input matrix?', COLOR_OPTIONS, 1,
          'It exists only while this sentence is being processed.',
          ['Ask whether it is stored or computed.', 'It is built fresh for each sentence.']),
        numTask(next(), 'Compute \u221a' + D + ' to two decimals. The paper multiplies the embedding values by it.', Math.sqrt(D), {
          fmt: 'fixed', prec: 2, tol: 0.006,
          hints: ['Use the square root key, or type sqrt(' + D + ') in the box.', 'The answer lies between ' + Math.floor(Math.sqrt(D)) + ' and ' + (Math.floor(Math.sqrt(D)) + 1) + '.', 'Worked answer: ' + fr(Math.sqrt(D), 2) + '.']
        }),
        numTask(next(), 'How many weights does the model save by reusing the table as the ' + D + ' by ' + intStr(Vc) + ' output layer?', table, {
          hints: ['The output layer would otherwise need its own matrix.', 'That matrix would be ' + D + ' \u00d7 ' + intStr(Vc) + '.', 'Worked answer: ' + intStr(table) + '.']
        })
      ],
      takeaway: 'The table is stored; the looked-up rows are computed. One table serves the input and the output side.',
      notes: [
        { label: 'Deck check', html: 'The paper multiplies the embedding values by \u221ad<sub>model</sub> before adding positions (Paper 3.4). The deck leaves this out, and the paper gives no reason for the scaling.' },
        { label: 'Source', html: 'Sharing the embedding and output weights follows Press and Wolf (2017), which the paper cites.' },
        { label: 'Confidence', html: 'High for the vocabulary, the sharing, and the scaling. Low for any explanation of the scaling: the common reading, that it keeps embeddings from being swamped by positional values, is an inference and not the paper’s claim.' }
      ]
    });
  })();

  // ----- Step 4 -----
  (function () {
    const next = counter(4), pos = cfg.pePos;
    const peLabels = Array.from({ length: dModel }, function (_, i) { return 'dim ' + i; });
    const lines = [];
    for (let i = 0; i < dModel / 2; i++) {
      const div = Math.pow(10000, (2 * i) / dModel), angle = pos / div;
      lines.push('pair ' + i + ': divisor 10000^(' + (2 * i) + '/' + dModel + ') = ' + fx(div) + ', angle = ' + pos + ' / ' + fx(div) + ' = ' + fx(angle));
      lines.push('dim ' + (2 * i) + ' = sin(' + fx(angle) + ') = ' + f3(Math.sin(angle)) + ', dim ' + (2 * i + 1) + ' = cos(' + fx(angle) + ') = ' + f3(Math.cos(angle)));
    }
    const tasks = [
      gridTask(next(), 'Compute the encoding for position 0.', {
        rowLabels: ['PE(0)'], colLabels: peLabels, expected: [sol.pe0], prec: P3, tol: TOL_PE,
        hints: ['At position 0 every angle is 0.', 'sin(0) = 0 and cos(0) = 1. Even dimensions use sine and odd dimensions use cosine.',
          'Worked answer: ' + vecStr(sol.pe0, fx) + '.']
      }),
      gridTask(next(), 'Compute the encoding for position ' + pos + ' to three decimals. Work in radians.', {
        rowLabels: ['PE(' + pos + ')'], colLabels: peLabels, expected: [sol.peP], prec: P3, tol: TOL_PE,
        hints: ['Each pair of dimensions shares one divisor, 10000^(2i/d<sub>model</sub>). Divide the position by it, then take the sine for the even dimension and the cosine for the odd one.',
          'With d<sub>model</sub> = ' + dModel + ':' + arith(lines),
          'Worked answer: ' + vecStr(sol.peP, f3) + '.'],
        diagnose: function (user) {
          const differs = sol.peDeg.some(function (v, c) { return !closeTo(v, sol.peP[c], TOL_PE); });
          if (differs && user[0].every(function (v, c) { return v !== null && closeTo(v, sol.peDeg[c], TOL_PE); })) {
            return 'Those values come from a calculator in degree mode. Switch it to radians.';
          }
          return null;
        }
      })
    ];
    if (dModel >= 4) {
      tasks.push(choiceTask(next(), 'Which pair changes faster as the position grows?',
        ['Dimensions (0, 1)', 'Dimensions (' + (dModel - 2) + ', ' + (dModel - 1) + ')', 'Both change at the same rate'], 0,
        'The first pair has the smallest divisor, so its angle grows fastest.',
        ['Compare the divisors of the two pairs.', 'A smaller divisor means a bigger change in angle for each step in position.']));
    }
    tasks.push(choiceTask(next(), 'Which color is the positional encoding?', COLOR_OPTIONS, 2,
      'A formula fixes it. Nothing is learned, and it does not depend on which words appear.',
      ['Ask whether training changes it.', 'It comes from sines and cosines of the position alone.']));
    tasks.push(choiceTask(next(), 'Attention with no position signal sees “dog bites man” and “man bites dog”. What can it not tell apart?',
      ['Word order', 'Which words are present', 'Word length', 'Capitalization'], 0,
      'Each word gets the same vector in both sentences, so the two look like the same bag of words.',
      ['Both sentences contain the same three words.', 'Self-attention treats its input as an unordered set.']));
    steps.push({
      num: 4, title: 'Positional encoding',
      point: 'Attention has no built-in sense of order, so the model adds a fixed position vector to every embedding before the first layer.',
      refs: 'Deck p. 4. Paper section 3.5.',
      idea: [
        'Self-attention treats its input as an unordered set. The fix is plain addition: input = embedding + positional encoding, both of shape T by d<sub>model</sub>.',
        '<p class="formula">PE(pos, 2i) = sin(pos / 10000<sup>2i/d_model</sup>)<br>PE(pos, 2i+1) = cos(pos / 10000<sup>2i/d_model</sup>)</p>',
        'Each pair of dimensions holds one sine and one cosine at one frequency. The wavelengths form a geometric progression from 2\u03c0 to 10000 \u00b7 2\u03c0 (Paper 3.5).',
        'The authors hypothesized that sinusoids make relative position easy to learn: for any fixed offset k, PE(pos + k) is a linear function of PE(pos). Learned position embeddings gave nearly identical results, so present the benefit as a hypothesis.'
      ],
      analogy: 'Picture a clock with many hands. Each sine-cosine pair is one hand: early pairs spin fast, later pairs spin slowly, and together they mark each position uniquely. Moving k positions ahead rotates every hand by a fixed angle, and a rotation is a linear function.',
      start: [],
      startNote: 'The toy token vectors in the next steps already include position (Deck p. 5). Do not add it again.',
      tasks: tasks,
      takeaway: 'Position enters once, by addition, from a fixed formula.',
      notes: [
        { label: 'Source', html: 'Earlier convolutional translation models learned one vector per position (Gehring et al. 2017). The fixed sinusoidal version is this paper’s contribution, credited to Noam Shazeer in the first-page note.' },
        { label: 'Confidence', html: 'High. The formulas, the wavelengths, and both hedges were checked against Paper 3.5.' }
      ]
    });
  })();

  // ----- Step 5 -----
  (function () {
    const next = counter(5), hd = cfg.heads[0], hs = M.heads[0], i = f0;
    const proj = function (word, sym, Wname, W, R) {
      return gridTask(next(), 'Compute the ' + word + ' of ' + who + ': ' + sym + ' = x ' + Wname + '.', {
        rowLabels: tk, colLabels: dimsL(dK), corner: word + ' of', expected: R, editRows: rows, fmt: 'exact', tol: TOL_EXACT,
        hints: [
          'Multiply the token’s vector by the matrix. Each entry of the result is the token’s vector dotted with one column of ' + Wname + '.',
          'For ' + tk[i] + ' = ' + vecStr(cfg.X[i], fx) + ':' + arith(R[i].map(function (v, c) {
            return 'entry ' + (c + 1) + ': ' + dotTerms(cfg.X[i], colOf(W, c), fx, fx) + ' = ' + fx(v);
          })),
          'Worked answer: ' + rowsStr(R, rows, fx) + '.'
        ]
      });
    };
    steps.push({
      num: 5, title: 'Queries, keys, values',
      point: 'Three learned matrices project each token’s vector three ways: a query (what I need), a key (what I offer), and a value (what I hand over).',
      refs: 'Deck p. 5 and 6. Paper sections 3.2 and 3.2.1.',
      idea: [
        'The paper defines attention as a function from a query and a set of key-value pairs to an output. The output is a weighted sum of the values, and each weight comes from a compatibility score between the query and one key (Paper 3.2).',
        'In self-attention all three come from the same input matrix X: Q = X ' + WQ + ', K = X ' + WK + ', V = X ' + WV + '. A projection is a full matrix multiplication, not a slice of the embedding.'
      ],
      analogy: 'Think of a library. Your query is the question you bring, each book’s key is its catalog card, and the value is the content you carry home. Ordinary lookup returns one book. Attention returns a blend of every book, weighted by how well each card matches your question.',
      start: [
        given('X', 'act', cfg.X, { sub: 'token vectors', rowLabels: tk, colLabels: dimsL(dModel) }),
        given(WQ, 'param', hd.WQ, { sub: 'head 1, ' + dModel + ' by ' + dK, rowLabels: dimsL(dModel), colLabels: dimsL(dK) }),
        given(WK, 'param', hd.WK, { sub: 'head 1', rowLabels: dimsL(dModel), colLabels: dimsL(dK) }),
        given(WV, 'param', hd.WV, { sub: 'head 1', rowLabels: dimsL(dModel), colLabels: dimsL(dK) })
      ],
      tasks: [
        proj('query', 'q', WQ, hd.WQ, hs.Q),
        proj('key', 'k', WK, hd.WK, hs.K),
        proj('value', 'v', WV, hd.WV, hs.V),
        choiceTask(next(), 'Which color is ' + WQ + '?', COLOR_OPTIONS, 0,
          'Training sets it, and it stays fixed for every sentence at inference.',
          ['Ask whether it is stored or computed.', 'It does not change when the sentence changes.']),
        choiceTask(next(), 'Which color is the query you just computed?', COLOR_OPTIONS, 1,
          'It is recomputed from scratch for every sentence.',
          ['Ask whether it survives after this sentence.', 'It depends on the token vectors.']),
        flashTask(next(), 'In one sentence each, say what a query, a key, and a value do.',
          'Query: what this token is looking for. Key: what a token advertises about itself. Value: what a token hands over when a query matches its key.')
      ],
      takeaway: 'Q, K, and V are three different views of the same tokens, each made by its own learned matrix.',
      notes: [
        { label: 'Source', html: 'Attention for translation began with additive scoring (Bahdanau et al. 2015). Dot-product scoring is usually credited to Luong et al. (2015); the paper names it without a citation. The paper introduces the query, key, and value vocabulary without citing a source. The nearest precedent found is the key-value memory network (<a href="https://aclanthology.org/D16-1147/">Miller et al. 2016</a>).' },
        { label: 'Confidence', html: 'High for the paper’s definitions. Medium for the Luong attribution. Low for the origin of the vocabulary.' }
      ]
    });
  })();

  // ----- Step 6 -----
  (function () {
    const next = counter(6), hs = M.heads[0], ho = ALT.heads[0], i = f0;
    const tasks = attentionTasks(next, hs, ho);
    const rawExps = hs.S[i].map(function (v) { return Math.exp(v); });
    const rawTotal = rawExps.reduce(function (a, b) { return a + b; }, 0);
    tasks.push(gridTask(next(), 'Skip the scaling for ' + tk[i] + ': apply softmax to its raw scores ' + vecStr(hs.S[i], fx) + '.', {
      rowLabels: [tk[i]], colLabels: tk, corner: 'asks / looks at', expected: [hs.Araw[i]],
      hints: ['Use the raw scores exactly as they are. Exponentiate, total, divide.',
        arith(tk.map(function (n, j) { return 'e^' + fx(hs.S[i][j]) + ' = ' + fr(rawExps[j], 3); }).concat(['total = ' + fr(rawTotal, 3)])),
        'Worked answer: ' + vecStr(hs.Araw[i], fd) + '.']
    }));
    const topRaw = Math.max.apply(null, hs.Araw[i]), topScaled = Math.max.apply(null, hs.A[i]);
    const sharper = topRaw > topScaled + 0.005 ? 0 : (topRaw < topScaled - 0.005 ? 1 : 2);
    tasks.push(choiceTask(next(), 'Compared with the scaled weights, the unscaled weights are:',
      ['Sharper: the largest weight grows', 'Flatter: the weights move toward equal', 'The same'], sharper,
      sharper === 0 ? 'Larger scores push softmax toward one winner. That saturation is what scaling guards against.'
        : 'Here the scores leave softmax unchanged. With unequal scores and d<sub>k</sub> above 1, skipping the scaling sharpens the weights.',
      ['Put the two rows of weights side by side.', 'Compare the largest weight in each row.']));
    tasks.push(numTask(next(), 'In this real model d<sub>k</sub> = ' + pdK + '. A raw score is ' + P.rawScore + '. What is the scaled score?', P.rawScore / Math.sqrt(pdK), {
      fmt: 'fixed', prec: 2, tol: 0.006,
      hints: ['Divide the raw score by \u221ad<sub>k</sub>.', '\u221a' + pdK + ' = ' + fx(Math.sqrt(pdK)) + ', so compute ' + P.rawScore + ' / ' + fx(Math.sqrt(pdK)) + '.',
        'Worked answer: ' + fr(P.rawScore / Math.sqrt(pdK), 2) + '.']
    }));
    tasks.push(choiceTask(next(), 'True or false: computing this attention row changes ' + WQ + '.', ['True', 'False'], 1,
      'Attention computes temporary activations. Only backpropagation during training changes ' + WQ + '.',
      ['Think about which color the scores and weights are.', 'Weights change only when a loss is backpropagated.']));
    steps.push({
      num: 6, title: 'Head 1 by hand',
      point: 'Scaled dot-product attention is four moves: score, scale, softmax, weighted sum.',
      refs: 'Deck p. 7. Paper section 3.2.1.',
      idea: [
        '<p class="formula">Attention(Q, K, V) = softmax(Q K<sup>T</sup> / \u221ad<sub>k</sub>) V</p>',
        'Why scale: the paper suspects that large dot products push softmax into regions with extremely small gradients. If the components of q and k are independent with mean 0 and variance 1, their dot product has variance d<sub>k</sub>. Dividing by \u221ad<sub>k</sub> brings the variance back to 1 (Paper 3.2.1).'
      ],
      analogy: 'Softmax splits a fixed budget of 100% attention. Scaling is a volume knob set before the split. Without it, one loud score takes nearly the whole budget, and the quiet scores get almost no gradient to learn from.',
      start: [
        given('Q', 'act', hs.Q, { sub: 'queries, head 1', rowLabels: tk, colLabels: dimsL(dK) }),
        given('K', 'act', hs.K, { sub: 'keys, head 1', rowLabels: tk, colLabels: dimsL(dK) }),
        given('V', 'act', hs.V, { sub: 'values, head 1', rowLabels: tk, colLabels: dimsL(dK) })
      ],
      tasks: tasks,
      takeaway: 'Scores say who matches whom. Softmax turns them into shares. The output is a blend of values in those shares.',
      notes: [
        { label: 'Source', html: 'Scaled dot-product attention is this paper’s contribution, credited to Noam Shazeer in the first-page note. The paper motivates the scaling by noting that additive attention beats unscaled dot-product attention at larger d<sub>k</sub>, citing Britz et al. (2017).' },
        { label: 'Confidence', html: 'High. The formula and the scaling argument were checked against Paper 3.2.1.' }
      ]
    });
  })();

  // ----- Step 7 -----
  (function () {
    const next = counter(7);
    let tasks = [], start = [];
    const idea = [
      'Stack the queries as the rows of Q and the keys as the rows of K. Then Q K<sup>T</sup> holds every score at once: each row is a token asking, each column a token being looked at. One matrix product replaces a loop over positions.',
      'When every score in a row ties, softmax splits attention evenly and the head outputs the plain average of the values.'
    ];
    if (h >= 2) {
      const hd = cfg.heads[1], hs = M.heads[1];
      idea.unshift('A second head has its own matrices, so it reads the same sentence differently. Its projections work exactly as in Step 5, so they are done for you here.');
      start = [
        given(WQ, 'param', hd.WQ, { sub: 'head 2', rowLabels: dimsL(dModel), colLabels: dimsL(dK) }),
        given(WK, 'param', hd.WK, { sub: 'head 2', rowLabels: dimsL(dModel), colLabels: dimsL(dK) }),
        given(WV, 'param', hd.WV, { sub: 'head 2', rowLabels: dimsL(dModel), colLabels: dimsL(dK) }),
        given('Q', 'act', hs.Q, { sub: 'queries, head 2', rowLabels: tk, colLabels: dimsL(dK) }),
        given('K', 'act', hs.K, { sub: 'keys, head 2', rowLabels: tk, colLabels: dimsL(dK) }),
        given('V', 'act', hs.V, { sub: 'values, head 2', rowLabels: tk, colLabels: dimsL(dK) })
      ];
      tasks = attentionTasks(next, hs, ALT.heads[1]);
    } else {
      idea.unshift('This problem set has one head, so there is no second head to compute. The two questions below still apply to any head.');
    }
    start.push(given('A', 'act', M.heads[0].A, { sub: 'head 1 weights, full matrix', rowLabels: tk, colLabels: tk, fmt: 'fixed', prec: d }));
    tasks.push(numTask(next(), 'Look at the full head 1 weight matrix above. What does each row sum to?', 1, {
      fmt: 'exact', tol: 0.011,
      hints: ['Softmax divides every entry by the row total.', 'Add the entries of any row.', 'Worked answer: 1.']
    }));
    tasks.push(numTask(next(), 'A ' + P.tieLen + '-token sentence passes through a head where every score ties. What weight does each token get?', 1 / P.tieLen, {
      fmt: 'exact', tol: 0.006,
      hints: ['Equal scores give equal weights.', 'The weights must sum to 1, so split 1 into ' + P.tieLen + ' equal parts.', 'Worked answer: 1/' + P.tieLen + ' = ' + fx(1 / P.tieLen) + '.']
    }));
    steps.push({
      num: 7, title: h >= 2 ? 'Head 2 by hand, and the matrix form' : 'The matrix form',
      point: h >= 2 ? 'A second head runs the same four moves with its own matrices and gets a different pattern.' : 'One matrix product computes every score at once.',
      refs: 'Deck p. 8. Paper section 3.2.1.',
      idea: idea,
      analogy: 'A vote that ends in a perfect tie splits the prize evenly. A head like that tells every token the same thing: the average of the sentence.',
      start: start,
      tasks: tasks,
      takeaway: 'Different matrices, different attention pattern. In matrix form, all tokens are scored in one product.',
      notes: [
        { label: 'Deck check', html: 'The deck’s head 2 is a constructed example of tied scores, not a result from the paper. The deck skips the scaling step on that page; scaling cannot break a tie.' },
        { label: 'Confidence', html: 'High for the arithmetic, which the app computes from the matrices shown.' }
      ]
    });
  })();

  // ----- Step 8 -----
  (function () {
    const next = counter(8), i = f0;
    const cLabels = [];
    for (let a = 0; a < h; a++) for (let b = 0; b < dK; b++) cLabels.push('h' + (a + 1) + '.' + (b + 1));
    const start = M.heads.map(function (hs, a) {
      return given('head ' + (a + 1), 'act', hs.O, { sub: 'output', rowLabels: tk, colLabels: dimsL(dK), fmt: 'fixed', prec: d });
    });
    start.push(given(WO, 'param', cfg.WO, { sub: (h * dK) + ' by ' + dModel, rowLabels: cLabels, colLabels: dimsL(dModel) }));
    const tasks = [];
    if (h >= 2) {
      tasks.push(gridTask(next(), 'Concatenate the head outputs of ' + who + '.', {
        rowLabels: tk, colLabels: cLabels, corner: 'concat of', expected: M.concat, alt: ALT.concat, editRows: rows,
        hints: ['Write head 1’s output, then head 2’s output, side by side in one vector.',
          'For ' + tk[i] + ': ' + M.heads.map(function (hs, a) { return 'head ' + (a + 1) + ' ' + vecStr(hs.O[i], fd); }).join(', then '),
          'Worked answer: ' + rowsStr(M.concat, rows, fd) + '.']
      }));
    }
    const cc = roundVec(M.concat[i], d);
    tasks.push(gridTask(next(), 'Multiply ' + (h >= 2 ? 'the concatenated vector' : 'the head output') + ' by ' + WO + ' to get the multi-head output.', {
      rowLabels: tk, colLabels: dimsL(dModel), corner: 'output of', expected: M.mha, alt: ALT.mha, editRows: rows,
      hints: ['Each entry of the result is the vector dotted with one column of ' + WO + '.',
        'For ' + tk[i] + ' = ' + vecStr(cc, fd) + ':' + arith(M.mha[i].map(function (v, c) {
          return 'entry ' + (c + 1) + ': ' + dotTerms(cc, colOf(cfg.WO, c), fd, fx) + ' = ' + fd(dot(cc, colOf(cfg.WO, c)));
        })) + exactNote,
        'Worked answer: ' + rowsStr(M.mha, rows, fd) + '.']
    }));
    const oneHead = D * pdK, allHeads = H * oneHead, block = 4 * allHeads;
    tasks.push(numTask(next(), 'Real model: how many weights are in one head’s ' + WQ + ', which is ' + D + ' by ' + pdK + '?', oneHead, {
      hints: ['Rows times columns.', D + ' \u00d7 ' + pdK + '.', 'Worked answer: ' + intStr(oneHead) + '.']
    }));
    tasks.push(numTask(next(), 'How many in all ' + H + ' heads’ ' + WQ + ' together?', allHeads, {
      hints: ['Multiply one head’s count by the number of heads.', H + ' \u00d7 ' + intStr(oneHead) + '. Notice it equals ' + D + ' \u00d7 ' + D + '.', 'Worked answer: ' + intStr(allHeads) + '.']
    }));
    tasks.push(numTask(next(), 'How many weights does one attention block hold across ' + WQ + ', ' + WK + ', ' + WV + ', and ' + WO + ', ignoring biases?', block, {
      hints: ['There are four matrices of the same total size.', '4 \u00d7 ' + intStr(allHeads) + '.', 'Worked answer: ' + intStr(block) + '.']
    }));
    steps.push({
      num: 8, title: 'Multi-head attention',
      point: 'Multi-head attention runs several small attention functions side by side, concatenates their outputs, and blends them with one more learned matrix, ' + WO + '.',
      refs: 'Deck p. 9, 10, and 12. Paper section 3.2.2.',
      idea: [
        '<p class="formula">MultiHead(Q, K, V) = Concat(head<sub>1</sub>, \u2026, head<sub>h</sub>) ' + WO + '</p>',
        'Each head has its own ' + WQ + ', ' + WK + ', and ' + WV + '. The paper says this lets the model attend to different representation subspaces at different positions, which a single averaging head inhibits (Paper 3.2.2).',
        'The budget stays flat. With h heads, each head works in d<sub>k</sub> = d<sub>model</sub> / h dimensions, so the total cost is similar to one full-size head. The concatenation joins activations, never weight matrices.'
      ],
      analogy: 'Eight reviewers read the same sentence, each with a different question in mind, and each writes a short note. ' + WO + ' is the editor who merges the notes into one report. Eight reviewers with short notebooks cost about the same as one reviewer with a long one.',
      start: start,
      tasks: tasks,
      takeaway: 'Several heads split the same budget into several viewpoints, and ' + WO + ' blends them back into one vector.',
      notes: [
        { label: 'Deck check', html: 'Deck p. 9 says dropping one head costs about 0.9 BLEU. The paper’s 0.9 gap compares two trained models: a one-head model scored 24.9 and the 8-head base scored 25.8 on the development set (Paper 6.2; Table 3, row A). Removing a single trained head is a later experiment: <a href="https://arxiv.org/abs/1905.10650">Michel et al. (2019)</a> found that only 8 of 96 encoder self-attention heads changed BLEU significantly when removed alone, and half of those changes were gains. The deck’s eight role labels and its Gaussian initialization are not in the paper.' },
        { label: 'Source', html: 'Multi-head attention is this paper’s contribution, credited to Noam Shazeer in the first-page note. Later pruning studies found that a few specialized heads do most of the work (Michel et al. 2019; <a href="https://aclanthology.org/P19-1580/">Voita et al. 2019</a>).' },
        { label: 'Confidence', html: 'High for the paper’s claims and for Michel et al. Medium for Voita et al., read in abstract only.' }
      ]
    });
  })();

  // ----- Step 9 -----
  (function () {
    const next = counter(9), i = f0;
    const xC = roundVec(M.norm1[i], p1), hC = roundVec(M.hidRelu[i], p1);
    const hasNeg = rows.some(function (r) { return M.hidPre[r].some(function (v) { return v < -1e-9; }); });
    const ffnW = 2 * D * F, ffnAll = ffnW + F + D, block = 4 * D * H * pdK, share = 100 * ffnW / (ffnW + block);
    const biasTerm = function (b) { return b === 0 ? '' : (b > 0 ? ' + ' + fx(b) : ' \u2212 ' + fx(-b)); };
    steps.push({
      num: 9, title: 'Feed-forward network',
      point: 'After attention blends information across tokens, a two-layer network transforms each token’s vector on its own.',
      refs: 'Deck p. 13. Paper section 3.3.',
      idea: [
        '<p class="formula">FFN(x) = max(0, x ' + W1 + ' + ' + B1 + ') ' + W2 + ' + ' + B2 + '</p>',
        'The network expands each vector, applies ReLU, and contracts back. In the paper that is 512 to 2,048 and back to 512. ReLU keeps positive values and sets negative values to zero (Paper 3.3).',
        'Attention moves information between tokens. The feed-forward network works within one token: one token’s output never depends on another token’s vector.'
      ],
      analogy: 'Attention is the meeting, and the feed-forward network is each attendee back at their own desk. They spread their notes across a large table, keep what is useful, and write a short summary.',
      start: [
        given('x', 'act', M.norm1, { sub: 'after the first Add and Norm, which you derive in Step 10', rowLabels: tk, colLabels: dimsL(dModel), fmt: 'fixed', prec: p1 }),
        given(W1, 'param', cfg.W1, { sub: dModel + ' by ' + dFF, rowLabels: dimsL(dModel), colLabels: dimsL(dFF) }),
        given(B1, 'param', [cfg.b1], { sub: 'bias', rowLabels: [''], colLabels: dimsL(dFF) }),
        given(W2, 'param', cfg.W2, { sub: dFF + ' by ' + dModel, rowLabels: dimsL(dFF), colLabels: dimsL(dModel) }),
        given(B2, 'param', [cfg.b2], { sub: 'bias', rowLabels: [''], colLabels: dimsL(dModel) })
      ],
      tasks: [
        gridTask(next(), 'Expand: compute x ' + W1 + ' + ' + B1 + ' for ' + who + '.', {
          rowLabels: tk, colLabels: dimsL(dFF), corner: 'hidden', expected: M.hidPre, alt: ALT.hidPre, editRows: rows, prec: p1,
          hints: ['Each hidden unit is x dotted with one column of ' + W1 + ', plus that unit’s bias.',
            'For ' + tk[i] + ' = ' + vecStr(xC, f1) + ':' + arith(M.hidPre[i].map(function (v, c) {
              return 'unit ' + (c + 1) + ': ' + dotTerms(xC, colOf(cfg.W1, c), f1, fx) + biasTerm(cfg.b1[c]) + ' = ' + f1(dot(xC, colOf(cfg.W1, c)) + cfg.b1[c]);
            })) + exactNote,
            'Worked answer: ' + rowsStr(M.hidPre, rows, f1) + '.']
        }),
        gridTask(next(), 'Apply ReLU to the hidden values.', {
          rowLabels: tk, colLabels: dimsL(dFF), corner: 'hidden', expected: M.hidRelu, alt: ALT.hidRelu, editRows: rows, prec: p1,
          hints: ['ReLU keeps positive values and replaces every negative value with 0.',
            'max(0, v) for each entry: a negative number becomes 0 and everything else stays.',
            'Worked answer: ' + rowsStr(M.hidRelu, rows, f1) + '.'],
          diagnose: function (user) {
            if (hasNeg && userMatches(user, M.hidPre, rows, tol)) return 'Some of those are still negative. ReLU sets every negative value to 0.';
            return null;
          }
        }),
        gridTask(next(), 'Contract: multiply by ' + W2 + ' and add ' + B2 + '.', {
          rowLabels: tk, colLabels: dimsL(dModel), corner: 'FFN of', expected: M.ffn, alt: ALT.ffn, editRows: rows, prec: p1,
          hints: ['Each output entry is the hidden vector dotted with one column of ' + W2 + ', plus that entry’s bias.',
            'For ' + tk[i] + ', hidden = ' + vecStr(hC, f1) + ':' + arith(M.ffn[i].map(function (v, c) {
              return 'entry ' + (c + 1) + ': ' + dotTerms(hC, colOf(cfg.W2, c), f1, fx) + biasTerm(cfg.b2[c]) + ' = ' + f1(dot(hC, colOf(cfg.W2, c)) + cfg.b2[c]);
            })) + exactNote,
            'Worked answer: ' + rowsStr(M.ffn, rows, f1) + '.']
        }),
        choiceTask(next(), 'Which part makes this network nonlinear?',
          ['The ReLU', 'The expansion to a wider layer', 'The contraction back', 'The biases'], 0,
          'Without the ReLU, two matrix multiplications collapse into one matrix. The ReLU is what lets the network compute things no single matrix can.',
          ['Two matrix products in a row equal one matrix product.', 'Only one operation in the formula is not a multiplication or an addition.']),
        numTask(next(), 'Real model: count the feed-forward weights, 2 \u00d7 ' + D + ' \u00d7 ' + intStr(F) + '.', ffnW, {
          hints: ['Two matrices: ' + D + ' by ' + intStr(F) + ' and ' + intStr(F) + ' by ' + D + '.', intStr(D * F) + ' + ' + intStr(D * F) + '.', 'Worked answer: ' + intStr(ffnW) + '.']
        }),
        numTask(next(), 'Now add the biases, ' + intStr(F) + ' + ' + D + ' more. What is the total?', ffnAll, {
          hints: ['Start from ' + intStr(ffnW) + '.', intStr(ffnW) + ' + ' + intStr(F) + ' + ' + D + '.', 'Worked answer: ' + intStr(ffnAll) + '.']
        }),
        numTask(next(), 'One attention block holds ' + intStr(block) + ' weights (Step 8). Of the attention block plus the feed-forward weights, what percent sits in the feed-forward network?', share, {
          fmt: 'fixed', prec: 1, tol: 0.6,
          hints: ['Divide the feed-forward weights by the sum of both counts.', intStr(ffnW) + ' / (' + intStr(ffnW) + ' + ' + intStr(block) + ').', 'Worked answer: about ' + fr(share, 1) + '%.']
        })
      ],
      takeaway: 'Attention blends across tokens. The feed-forward network reshapes each token on its own, and the ReLU is what makes that reshaping nonlinear.',
      notes: [
        { label: 'Deck check', html: 'Deck p. 13 says this network holds the vast majority of the learned parameters. In the base model it holds about two-thirds of an encoder layer, half of a decoder layer, and about 40% of the whole model. The shared embedding table and the attention blocks hold about 30% each.' },
        { label: 'Source', html: 'The position-wise feed-forward sub-layer is this paper’s design (Paper 3.3). The paper cites no source for ReLU; Nair and Hinton (2010) is a common citation.' },
        { label: 'Confidence', html: 'High for the formula and the sizes. Medium for the parameter shares, which assume a 37,000-token table and no attention biases.' }
      ]
    });
  })();

  // ----- Step 10 -----
  (function () {
    const next = counter(10), i = f0;
    const a1 = roundVec(M.add1[i], d), l1 = M.ln1[i];
    const a2 = roundVec(M.add2[i], p1), l2 = M.ln2[i];
    const xi = cfg.X[i], mh = roundVec(M.mha[i], d);
    const n1 = roundVec(M.norm1[i], p1), ff = roundVec(M.ffn[i], p1);
    const col = function (arr, key) { return arr.map(function (o) { return [o[key]]; }); };
    const zeroStd = rows.some(function (r) { return M.ln1[r].std < 1e-9 || M.ln2[r].std < 1e-9; });
    const devs = a1.map(function (v) { return v - l1.mean; });
    steps.push({
      num: 10, title: 'Add and Norm, and one encoder layer end to end',
      point: 'Every sub-layer’s output is added back to its input and then normalized: LayerNorm(x + Sublayer(x)).',
      refs: 'Deck p. 14 and 15. Paper sections 3.1 and 5.4.',
      idea: [
        'The Add is a residual connection. The sub-layer computes a change, and the original vector travels around it and is added back (He et al. 2016). Gradients travel the same wire in reverse, which helps deep stacks train.',
        'The Norm is layer normalization. For each token’s vector it subtracts the mean, divides by the standard deviation, then applies a trainable gain and bias (Ba et al. 2016). Use a gain of 1 and a bias of 0 here.',
        'During training the paper also applies dropout, at a rate of 0.1, to each sub-layer’s output before the addition (Paper 5.4).' +
          (zeroStd ? ' One vector here is constant, so its standard deviation is 0. Real layers add a tiny epsilon; enter zeros for its normalized values.' : '')
      ],
      analogy: 'Add is track changes: the sub-layer proposes an edit and the original text stays on the page. Norm converts a set of exam scores to z-scores: the ranking survives and the scale becomes standard.',
      start: [
        given('x', 'act', cfg.X, { sub: 'layer input', rowLabels: tk, colLabels: dimsL(dModel) }),
        given('MHA(x)', 'act', M.mha, { sub: 'multi-head output, Step 8', rowLabels: tk, colLabels: dimsL(dModel), fmt: 'fixed', prec: d }),
        given('FFN', 'act', M.ffn, { sub: 'feed-forward output, Step 9', rowLabels: tk, colLabels: dimsL(dModel), fmt: 'fixed', prec: p1 })
      ],
      tasks: [
        gridTask(next(), 'Add: the input of ' + who + ' plus its multi-head output.', {
          rowLabels: tk, colLabels: dimsL(dModel), corner: 'sum for', expected: M.add1, alt: ALT.add1, editRows: rows,
          hints: ['Add the two vectors slot by slot.',
            'For ' + tk[i] + ': ' + vecStr(xi, fx) + ' + ' + vecStr(mh, fd),
            'Worked answer: ' + rowsStr(M.add1, rows, fd) + '.']
        }),
        gridTask(next(), 'Find the mean of that sum.', {
          rowLabels: tk, colLabels: ['mean'], expected: col(M.ln1, 'mean'), alt: col(ALT.ln1, 'mean'), editRows: rows, prec: p1,
          hints: ['Add the entries and divide by how many there are.',
            'For ' + tk[i] + ': (' + a1.map(fd).join(' + ') + ') / ' + dModel,
            'Worked answer: ' + rows.map(function (r) { return tk[r] + ' ' + f1(M.ln1[r].mean); }).join('; ') + '.']
        }),
        gridTask(next(), 'Find its standard deviation: the square root of the average squared distance from the mean.', {
          rowLabels: tk, colLabels: ['std'], expected: col(M.ln1, 'std'), alt: col(ALT.ln1, 'std'), editRows: rows, prec: p1,
          hints: ['Subtract the mean from each entry, square the results, average the squares, then take the square root.',
            'For ' + tk[i] + ':' + arith(['distances from the mean: ' + vecStr(devs, f1),
              'squares: ' + vecStr(devs.map(function (v) { return v * v; }), f1),
              'average of the squares: ' + f1(l1.std * l1.std), 'square root: ' + f1(l1.std)]),
            'Worked answer: ' + rows.map(function (r) { return tk[r] + ' ' + f1(M.ln1[r].std); }).join('; ') + '.'],
          diagnose: function (user) {
            const hit = rows.every(function (r, n) {
              return user[n][0] !== null && closeTo(user[n][0], M.ln1[r].sampleStd, tol) && !closeTo(M.ln1[r].sampleStd, M.ln1[r].std, tol);
            });
            return hit ? 'You divided by n \u2212 1. Layer normalization uses the plain average of the squared distances, so divide by n.' : null;
          }
        }),
        gridTask(next(), 'Normalize: subtract the mean from each entry and divide by the standard deviation.', {
          rowLabels: tk, colLabels: dimsL(dModel), corner: 'normalized', expected: M.norm1, alt: ALT.norm1, editRows: rows, prec: p1,
          hints: ['(entry \u2212 mean) / standard deviation, entry by entry.',
            'For ' + tk[i] + ', with mean ' + f1(l1.mean) + ' and standard deviation ' + f1(l1.std) + ':' + arith(a1.map(function (v, c) {
              return 'entry ' + (c + 1) + ': (' + fd(v) + ' \u2212 ' + f1(l1.mean) + ') / ' + f1(l1.std) + ' = ' + f1(l1.out[c]);
            })),
            'Worked answer: ' + rowsStr(M.norm1, rows, f1) + '.'],
          after: 'This is the vector that Step 9 fed through the feed-forward network.'
        }),
        gridTask(next(), 'Second Add: add the feed-forward output (Step 9) to the normalized vector you just found.', {
          rowLabels: tk, colLabels: dimsL(dModel), corner: 'sum for', expected: M.add2, alt: ALT.add2, editRows: rows, prec: p1,
          hints: ['The input to this Add is the normalized vector, not the original token vector.',
            'For ' + tk[i] + ': ' + vecStr(n1, f1) + ' + ' + vecStr(ff, f1),
            'Worked answer: ' + rowsStr(M.add2, rows, f1) + '.']
        }),
        gridTask(next(), 'Second Norm: normalize that sum. This is the layer’s output.', {
          rowLabels: tk, colLabels: dimsL(dModel), corner: 'layer output', expected: M.norm2, alt: ALT.norm2, editRows: rows, prec: p1,
          hints: ['The same moves as before: mean, standard deviation, then (entry \u2212 mean) / standard deviation.',
            'For ' + tk[i] + ' = ' + vecStr(a2, f1) + ': mean ' + f1(l2.mean) + ', standard deviation ' + f1(l2.std) + '.',
            'Worked answer: ' + rowsStr(M.norm2, rows, f1) + '.']
        }),
        choiceTask(next(), 'A layer takes a T by d<sub>model</sub> matrix. What shape does it return?',
          ['T by d<sub>model</sub>', 'T by d<sub>ff</sub>', 'd<sub>model</sub> by d<sub>model</sub>', '1 by d<sub>model</sub>'], 0,
          'Same shape in and out, so each layer’s output can feed the next layer unchanged.',
          ['Compare the vector you started with and the one you ended with.', 'The layers stack, so the output must fit the next layer’s input.'])
      ],
      takeaway: 'You have now run one token through a whole encoder layer. The real model does this for every token, six times.',
      notes: [
        { label: 'Deck check', html: 'Deck p. 14 says Add and Norm introduce zero new parameters. That is true for Add, not for Norm: layer normalization carries a trainable gain and bias for every dimension it normalizes (<a href="https://arxiv.org/abs/1607.06450">Ba et al. 2016</a>), which is 2 \u00d7 512 = 1,024 parameters per LayerNorm. The deck also says training 12 stacked layers would be impossible without them; the paper makes no such claim.' },
        { label: 'Source', html: 'Residual connections come from He et al. (2016), layer normalization from Ba et al. (2016), and dropout from Srivastava et al. (2014). The paper cites all three.' },
        { label: 'Confidence', html: 'High for the formula and for the gain and bias in Ba et al. Medium that the paper’s own model kept the gain and bias, because it cites layer normalization without listing its parameters.' }
      ]
    });
  })();

  // ----- Step 11 -----
  (function () {
    const next = counter(11), hs = M.heads[0], ho = ALT.heads[0];
    const mrows = everyone ? rows : [f0 < T - 1 ? f0 : 0];
    const m = mrows[0], L = P.maskLen;
    const mwho = everyone ? 'every token' : tk[m];
    const ssC = roundVec(hs.Ss[m], d);
    const exps = ssC.map(function (v, j) { return j > m ? 0 : Math.exp(v); });
    const total = exps.reduce(function (a, b) { return a + b; }, 0);
    const aC = roundVec(hs.AM[m], d);
    steps.push({
      num: 11, title: 'Decoder masked self-attention',
      point: 'The decoder’s self-attention hides later positions, so each prediction depends only on the tokens before it.',
      refs: 'Deck p. 16. Paper sections 3.1 and 3.2.3.',
      idea: [
        'The decoder generates one token at a time, and each new token becomes input for the next. In training, the whole target sentence goes in at once, shifted right by one position, so position i receives the correct tokens that precede it.',
        'The mask keeps that honest. Before softmax, it sets every score for a later position to \u2212\u221e. Because e<sup>\u2212\u221e</sup> = 0, those positions get exactly zero weight (Paper 3.2.3).',
        'The mask is a fixed operation (grey). It is the only difference between decoder self-attention and encoder self-attention. Here the tokens sit in the order shown: ' + tk.map(function (n, j) { return n + ' is position ' + (j + 1); }).join(', ') + '.'
      ],
      analogy: 'Picture a fill-in-the-blank exam with a sheet of paper covering everything below the current line. You may reread what is already written, never what comes next.',
      start: [
        given('scaled scores', 'act', hs.Ss, { sub: 'head 1, before the mask', rowLabels: tk, colLabels: tk, fmt: 'fixed', prec: d }),
        given('V', 'act', hs.V, { sub: 'values, head 1', rowLabels: tk, colLabels: dimsL(dK) })
      ],
      tasks: [
        gridTask(next(), 'Apply the mask to the scaled scores of ' + mwho + '.', {
          rowLabels: tk, colLabels: tk, corner: 'asks / looks at', expected: hs.SsM, alt: ho.SsM, editRows: mrows,
          note: 'Type -inf for \u2212\u221e.',
          hints: ['Replace the score of every later position with \u2212\u221e. Earlier positions and the token itself keep their scores.',
            tk[m] + ' is position ' + (m + 1) + (m < T - 1 ? ', so ' + tk.slice(m + 1).join(' and ') + ' must be blocked.' : ', the last one, so nothing is blocked.'),
            'Worked answer: ' + rowsStr(hs.SsM, mrows, fd) + '.']
        }),
        gridTask(next(), 'Apply softmax to the masked scores.', {
          rowLabels: tk, colLabels: tk, corner: 'asks / looks at', expected: hs.AM, alt: ho.AM, editRows: mrows,
          hints: ['A blocked position contributes e<sup>\u2212\u221e</sup> = 0, so it gets zero weight. The remaining weights still sum to 1.',
            'For ' + tk[m] + ':' + arith(tk.map(function (n, j) {
              return j > m ? 'e^(\u2212\u221e) = 0' : 'e^' + fd(ssC[j]) + ' = ' + fr(exps[j], 3);
            }).concat(['total = ' + fr(total, 3)])) + exactNote,
            'Worked answer: ' + rowsStr(hs.AM, mrows, fd) + '.']
        }),
        gridTask(next(), 'Compute the new head 1 output.', {
          rowLabels: tk, colLabels: dimsL(dK), corner: 'output of', expected: hs.OM, alt: ho.OM, editRows: mrows,
          hints: ['The same weighted sum as before, with the masked weights.',
            'For ' + tk[m] + ': ' + tk.map(function (n, j) { return fd(aC[j]) + ' \u00d7 ' + vecStr(hs.V[j], fx); }).join(' + '),
            'Worked answer: ' + rowsStr(hs.OM, mrows, fd) + '.']
        }),
        choiceTask(next(), 'Does the mask change the row of ' + tk[T - 1] + ', the last token?',
          ['No: the last position may see every token', 'Yes: it loses its own score', 'Yes: every row changes'], 0,
          'Nothing comes after the last position, so nothing is blocked.',
          ['List the positions that come after it.', 'The mask only blocks later positions.']),
        numTask(next(), 'A target has ' + L + ' tokens. How many of its ' + (L * L) + ' score cells does the mask block?', L * (L - 1) / 2, {
          hints: ['Row 1 blocks ' + (L - 1) + ' cells, row 2 blocks ' + (L - 2) + ', and so on.',
            Array.from({ length: L - 1 }, function (_, q) { return L - 1 - q; }).join(' + '),
            'Worked answer: ' + (L * (L - 1) / 2) + '.']
        }),
        choiceTask(next(), 'Why are the decoder’s inputs shifted right by one position?',
          ['So position i receives the token before the one it must predict', 'So the mask becomes square', 'So the encoder and decoder share weights', 'So softmax sums to 1'], 0,
          'Unshifted, the model would receive the very token it is asked to predict.',
          ['Think about what the decoder is asked to output at position i.', 'Its input at position i must not be the answer for position i.'])
      ],
      takeaway: 'One fixed mask turns self-attention into something that can be trained on whole sentences without seeing the future.',
      notes: [
        { label: 'Deck check', html: 'The deck’s mask matrix shows 1 for allowed cells. An additive mask uses 0 there, and the paper describes only setting the blocked scores to \u2212\u221e (Paper 3.2.3). The deck’s version still yields the right weights, because adding 1 to every allowed score in a row leaves softmax unchanged. The deck also labels the first MatMul box as learned weights; that box multiplies Q by K<sup>T</sup>, which are two activations.' },
        { label: 'Source', html: 'Generating each token from the earlier ones follows Graves (2013), which the paper cites. The mask is the paper’s own device. This training setup is widely called teacher forcing, a term the paper does not use (Williams and Zipser 1989).' },
        { label: 'Confidence', html: 'High for the paper’s facts. Medium for the teacher forcing citation.' }
      ]
    });
  })();

  // ----- Step 12 -----
  (function () {
    const next = counter(12), S = P.srcLen, Tg = P.tgtLen;
    const sources = ['The previous decoder layer', 'The final encoder output', 'The embedding table'];
    steps.push({
      num: 12, title: 'Encoder-decoder attention',
      point: 'The decoder’s second attention block is where the output side reads the input side: queries come from the decoder, keys and values from the encoder’s output.',
      refs: 'Deck p. 17. Paper section 3.2.3.',
      idea: [
        'The machinery is Step 6 unchanged. Only the sources of Q, K, and V differ. Every decoder position can attend over every source position (Paper 3.2.3).',
        '<table class="ref"><thead><tr><th>Where attention is used</th><th>Queries come from</th><th>Keys and values come from</th><th>Causal mask</th></tr></thead>' +
          '<tbody><tr><th scope="row">Encoder self-attention</th><td>Previous encoder layer</td><td>Previous encoder layer</td><td>No</td></tr>' +
          '<tr><th scope="row">Decoder self-attention</th><td>Previous decoder layer</td><td>Previous decoder layer</td><td>Yes</td></tr>' +
          '<tr><th scope="row">Encoder-decoder attention</th><td>Previous decoder layer</td><td>Final encoder output</td><td>No</td></tr></tbody></table>',
        'All decoder layers read the same final encoder output. Each decoder layer projects it with its own ' + WK + ' and ' + WV + '.'
      ],
      analogy: 'A translator drafting a sentence glances back at the source text before each word. The glance is the query: what do I need next? The source tokens’ keys answer with what each one offers.',
      start: [],
      tasks: [
        gridTask(next(), 'The source has ' + S + ' tokens and the decoder has produced ' + Tg + '. What shape is the attention-weight matrix in this block?', {
          rowLabels: ['weights'], colLabels: ['rows', 'columns'], expected: [[Tg, S]], fmt: 'int', tol: 0.01,
          hints: ['Rows are the tokens that ask. Columns are the tokens being looked at.',
            'The decoder positions ask, and the source positions are looked at.',
            'Worked answer: ' + Tg + ' by ' + S + '.']
        }),
        choiceTask(next(), 'In this block, where do the queries come from?', sources, 0,
          'The decoder asks the question: what do I need for the next token?',
          ['The side that is generating asks.', 'Check the table above.']),
        choiceTask(next(), 'Where do the keys and values come from?', sources, 1,
          'The encoder’s final output is the memory the decoder reads.',
          ['The side that was read supplies the content.', 'Check the table above.']),
        choiceTask(next(), 'Why does this block need no causal mask?',
          ['The whole source sentence is known before decoding starts', 'The source is shorter than the target', 'Softmax already hides later tokens'], 0,
          'Nothing in the source is in the future, so nothing can leak.',
          ['The mask exists to hide tokens that have not been generated yet.', 'Ask whether any source token is unknown during decoding.']),
        gridTask(next(), 'How many attention blocks does one decoder layer hold? How many full sets of ' + WQ + ', ' + WK + ', ' + WV + ', ' + WO + '?', {
          rowLabels: ['decoder layer'], colLabels: ['blocks', 'sets of matrices'], expected: [[2, 2]], fmt: 'int', tol: 0.01,
          hints: ['Masked self-attention is one block. Encoder-decoder attention is another.', 'Each block has its own four matrices.', 'Worked answer: 2 and 2.']
        })
      ],
      takeaway: 'Same attention, different sources: the decoder asks, and the encoder’s output answers.',
      notes: [
        { label: 'Deck check', html: 'The note on deck p. 17, totaling four matrices, is ambiguous. Each attention block has its own ' + WQ + ', ' + WK + ', ' + WV + ', and ' + WO + '. A decoder layer has two blocks, so it holds two full sets.' },
        { label: 'Source', html: 'This block follows the encoder-decoder attention of earlier translation models, which began with Bahdanau et al. (2015). The paper says so and also cites Wu et al. (2016) and Gehring et al. (2017).' },
        { label: 'Confidence', html: 'High. All three uses of attention were checked against Paper 3.2.3.' }
      ]
    });
  })();

  // ----- Step 13 -----
  (function () {
    const next = counter(13), tg = cfg.target;
    let oth = tg === 0 ? 1 : 0;
    M.probs.forEach(function (p, j) { if (j !== tg && p < M.probs[oth]) oth = j; });
    const exps = M.logits.map(function (v) { return Math.exp(v); });
    const total = exps.reduce(function (a, b) { return a + b; }, 0);
    const pT = roundTo(M.probs[tg], P3), pO = roundTo(M.probs[oth], P3);
    const lT = M.losses[tg], lO = M.losses[oth];
    const bigger = Math.abs(lT - lO) < 1e-9 ? 2 : (lT > lO ? 0 : 1);
    const lossTask = function (j, p) {
      return numTask(next(), 'Compute the loss if the correct token is ' + tk[j] + '.', M.losses[j], {
        alt: [[ALT.losses[j]]], fmt: 'fixed', prec: P3, tol: Math.max(tol, 0.006),
        hints: ['Cross-entropy is the negative natural log of the probability given to the correct token.',
          '\u2212ln(' + f3(p) + '). You can type -ln(' + fr(p, P3).replace('\u2212', '-') + ') in the box.',
          'Worked answer: ' + f3(M.losses[j]) + '.'],
        diagnose: function (user) {
          const v = user[0][0], wrong = -Math.log(p) / Math.LN10;
          if (v !== null && closeTo(v, wrong, 0.006) && !closeTo(wrong, M.losses[j], 0.006)) {
            return 'That is log base 10. Cross-entropy uses the natural log, ln.';
          }
          return null;
        }
      });
    };
    steps.push({
      num: 13, title: 'Linear, softmax, and training',
      point: 'The decoder’s final vector becomes one score per vocabulary token, softmax turns the scores into probabilities, and training adjusts every navy matrix to favor the correct token.',
      refs: 'Deck p. 18. Paper sections 3.4, 5.3, 5.4, and 6.1.',
      idea: [
        'The linear layer reuses the embedding table as its output matrix, giving one score (a logit) per token: the decoder output dotted with that token’s embedding (Paper 3.4). Softmax converts the logits into probabilities that sum to 1.',
        'The loss is cross-entropy: the negative natural log of the probability given to the correct token. Backpropagation passes the error to every learned parameter.',
        'The paper trained with Adam, 4,000 warmup steps, dropout of 0.1, and label smoothing of 0.1. It decoded with beam search, not by always taking the top token (Paper 5.3, 5.4, and 6.1).'
      ],
      analogy: 'The linear layer is a ballot count: one raw tally per candidate token. Softmax converts tallies into vote shares. Weight tying means the model reads words in and writes words out with the same dictionary.',
      start: [
        given('E', 'param', cfg.X, { sub: 'token embeddings, reused as the output layer', rowLabels: tk, colLabels: dimsL(dModel) }),
        given('h', 'act', [cfg.decOut], { sub: 'decoder output', rowLabels: [''], colLabels: dimsL(dModel) })
      ],
      tasks: [
        gridTask(next(), 'Compute each token’s logit: h dotted with that token’s embedding.', {
          rowLabels: ['logit'], colLabels: tk, expected: [M.logits], fmt: 'exact', tol: TOL_EXACT,
          hints: ['One dot product per token in the vocabulary.',
            arith(tk.map(function (n, j) { return n + ': ' + dotTerms(cfg.decOut, cfg.X[j], fx, fx) + ' = ' + fx(M.logits[j]); })),
            'Worked answer: ' + vecStr(M.logits, fx) + '.']
        }),
        gridTask(next(), 'Apply softmax to the logits.', {
          rowLabels: ['probability'], colLabels: tk, expected: [M.probs], prec: P3, tol: Math.max(tol, 0.002),
          hints: ['Exponentiate each logit, add the results, then divide each one by the total.',
            arith(tk.map(function (n, j) { return 'e^' + fx(M.logits[j]) + ' = ' + fr(exps[j], 3); }).concat(['total = ' + fr(total, 3)])),
            'Worked answer: ' + vecStr(M.probs, f3) + '.']
        }),
        lossTask(tg, pT),
        lossTask(oth, pO),
        choiceTask(next(), 'Which correct token gives the larger loss?', [tk[tg], tk[oth], 'They are equal'], bigger,
          'The lower the probability the model gave the correct token, the larger the loss. Backpropagation then adjusts the navy weights to raise that probability.',
          ['Compare your two answers.', 'A small probability has a large negative log.']),
        numTask(next(), 'In the real model the vocabulary has ' + intStr(Vc) + ' tokens. How long is the logit vector?', Vc, {
          hints: ['There is one logit per token in the vocabulary.', 'The linear layer maps ' + D + ' numbers to one score per token.', 'Worked answer: ' + intStr(Vc) + '.']
        })
      ],
      takeaway: 'A vector becomes a probability for every token, and the loss measures how much probability the right one received.',
      notes: [
        { label: 'Deck check', html: 'Deck p. 18 shows a target of 100%. With label smoothing of 0.1, the training target is not a pure one-hot vector; the paper reports that smoothing hurt perplexity but improved accuracy and BLEU (Paper 5.4). The deck also treats the highest probability as the next token, which is greedy decoding. The paper used beam search with a beam size of 4 and a length penalty of 0.6 (Paper 6.1).' },
        { label: 'Source', html: 'Weight tying follows Press and Wolf (2017). Label smoothing follows Szegedy et al. (2016). Adam is from Kingma and Ba (2015). The paper cites all three.' },
        { label: 'Confidence', html: 'High. Each setting was checked against Paper 5.3, 5.4, and 6.1.' }
      ]
    });
  })();

  // ----- Step 14 -----
  (function () {
    const next = counter(14);
    const cost = function (n) {
      const sa = n * n * D, rn = n * D * D;
      return { sa: sa, rn: rn, which: sa < rn ? 0 : (sa > rn ? 1 : 2), factor: Math.max(sa, rn) / Math.min(sa, rn) };
    };
    const layers = ['Self-attention', 'Recurrent', 'They match'];
    const costTasks = function (n) {
      const c = cost(n);
      return [
        gridTask(next(), 'For n = ' + intStr(n) + ' and d = ' + D + ', compute n\u00b2 \u00b7 d and n \u00b7 d\u00b2.', {
          rowLabels: ['work'], colLabels: ['self-attention, n\u00b2 \u00b7 d', 'recurrent, n \u00b7 d\u00b2'], expected: [[c.sa, c.rn]], fmt: 'int', tol: 0.01,
          hints: ['Square one quantity, then multiply by the other.',
            arith([intStr(n) + ' \u00d7 ' + intStr(n) + ' \u00d7 ' + D, intStr(n) + ' \u00d7 ' + D + ' \u00d7 ' + D]),
            'Worked answer: ' + intStr(c.sa) + ' and ' + intStr(c.rn) + '.']
        }),
        choiceTask(next(), 'Which layer does less work at n = ' + intStr(n) + '?', layers, c.which,
          c.which === 2 ? 'The two costs are equal when n equals d.' : layers[c.which] + ' does less, by a factor of about ' + fx(roundTo(c.factor, 1)) + '.',
          ['Compare the two numbers you just computed.', 'The smaller number is less work.'])
      ];
    };
    const tasks = costTasks(P.nShort).concat(costTasks(P.nLong));
    tasks.push(numTask(next(), 'At what n do the two costs match when d = ' + D + '?', D, {
      hints: ['Set n\u00b2 \u00b7 d equal to n \u00b7 d\u00b2.', 'Divide both sides by n \u00b7 d.', 'Worked answer: n = ' + D + '.']
    }));
    tasks.push(numTask(next(), 'The best earlier English-German ensemble scored 26.36 BLEU and the big Transformer scored 28.4 (Paper, Table 2). What is the margin?', 2.04, {
      fmt: 'fixed', prec: 2, tol: 0.006,
      hints: ['Subtract the ensemble’s score from the Transformer’s.', '28.4 \u2212 26.36.', 'Worked answer: 2.04 BLEU.']
    }));
    tasks.push(choiceTask(next(), 'A decoder-only model has no encoder. Which sub-layer from Step 2 disappears?',
      ['Encoder-decoder attention', 'Masked self-attention', 'The feed-forward network'], 0,
      'With no encoder output to read, that block has nothing to attend to. The causal mask stays.',
      ['One decoder sub-layer exists only to read the encoder.', 'It is the block from Step 12.']));
    tasks.push(choiceTask(next(), 'An encoder-only model such as BERT drops which mask?',
      ['The causal mask, so each token sees both sides', 'None: it keeps the causal mask', 'The padding of the vocabulary'], 0,
      'Without the causal mask, every token can attend to the tokens on both sides of it.',
      ['Encoder self-attention in Step 12 has no mask of this kind.', 'BERT reads in both directions.']));
    steps.push({
      num: 14, title: 'Complexity, results, and legacy',
      point: 'Self-attention trades a cost that grows with the square of the sequence length for full parallelism. In 2017 that trade won on both translation quality and training cost.',
      refs: 'Deck p. 19, 20, and 21. Paper sections 4, 5.2, 6.1, and 6.2.',
      idea: [
        'Self-attention costs n\u00b2 \u00b7 d per layer, and a recurrent layer costs n \u00b7 d\u00b2. Self-attention is the cheaper of the two whenever n is smaller than d. The paper says that is usually true for sentences split into subword units (Paper 4).',
        'The n\u00b2 term is also the architecture’s main limit. Every token scores every other token, so memory grows with the square of the input length.',
        'The big model reached 28.4 BLEU on English-German after 3.5 days on 8 P100 GPUs, and the base model reached 27.3 after 12 hours (Paper 5.2 and 6.1).',
        'Later models kept the layer and dropped one stack. Encoder-only models such as BERT read in both directions (Devlin et al. 2019). Decoder-only models such as GPT keep the decoder and its causal mask (Radford et al. 2018).'
      ],
      analogy: 'A round-table meeting of n people needs about n\u00b2 pairwise exchanges, but they all happen at once. A relay needs only n hand-offs, but each one waits for the one before.',
      start: [],
      tasks: tasks,
      takeaway: 'Short sequences favor self-attention on cost as well as speed. Long sequences are where the n\u00b2 term bites.',
      notes: [
        { label: 'Deck check', html: 'Three numbers on deck p. 20 need a correction before you cite them. The gap over the best ensemble is 2.04, not 2.1. The English-French score is 41.0 in the conference version and 41.8 in the abstract and Table 2 of the current arXiv version. The paper does not say recurrent models needed months of training; it compares training cost in floating-point operations.' },
        { label: 'Source', html: 'The complexity comparison is the paper’s own (Paper 4, Table 1). BERT and GPT are the best-known encoder-only and decoder-only descendants.' },
        { label: 'Confidence', html: 'High for the paper’s numbers. Medium for the BERT and GPT descriptions.' }
      ]
    });
  })();

  // ----- Step 15 -----
  (function () {
    const next = counter(15);
    const cards = [
      ['Why divide the dot product by \u221ad<sub>k</sub>?', 'Large dot products push softmax into regions with tiny gradients. Dividing by \u221ad<sub>k</sub> keeps the scores’ variance near 1 under the paper’s footnote assumptions (Paper 3.2.1).', 'Step 6'],
      ['Why sinusoids for position, and how strongly does the paper claim their benefit?', 'A fixed offset becomes a linear function of the encoding, which may help relative attention and extrapolation to longer sequences. The claim is hedged, and learned embeddings scored nearly the same (Paper 3.5).', 'Step 4'],
      ['Does computing attention change the model’s weights?', 'No. Attention computes activations for one input. Weights change only through backpropagation during training.', 'Steps 5 and 6'],
      ['Why several heads instead of one large head, and what does it cost?', 'Separate heads attend to different subspaces, which one averaging head cannot do. The cost stays about the same because each head is a fraction of the size (Paper 3.2.2).', 'Step 8'],
      ['Name the three places the model uses attention and what differs among them.', 'Encoder self-attention, masked decoder self-attention, and encoder-decoder attention. They differ in where Q, K, and V come from and in whether a causal mask applies.', 'Step 12'],
      ['What does the feed-forward network add that attention lacks?', 'A nonlinear transformation of each token’s own vector. Attention only blends vectors across tokens.', 'Step 9'],
      ['What do the residual connection and layer normalization each do?', 'The residual connection preserves the input and gives gradients a direct path back. Layer normalization keeps each vector on a standard scale.', 'Step 10'],
      ['How does the decoder avoid seeing the answer during training?', 'The inputs are shifted right by one position, and the causal mask gives every later position zero weight.', 'Step 11'],
      ['Trace one token from ID to next-token probability. Name every navy matrix on the way.', 'The embedding table first. Then, in each layer, ' + WQ + ', ' + WK + ', ' + WV + ', ' + WO + ', the two feed-forward matrices, and the LayerNorm gains and biases. Each decoder layer adds a second attention set. The output layer reuses the embedding table.', 'Steps 3 to 13'],
      ['When is self-attention cheaper than recurrence, and when is it not?', 'Cheaper while the sequence is shorter than the vector size (n below d). Costlier for long inputs, because its cost grows with n\u00b2.', 'Step 14'],
      ['Name two deck claims you would correct if challenged, and give the source for each.', 'Two clear ones: the 0.9 BLEU figure compares a one-head model with the 8-head base and is not about dropping a head (Paper 6.2; Michel et al. 2019). Layer normalization has a trainable gain and bias, so Add and Norm is not parameter-free (Ba et al. 2016).', 'Deck checks']
    ];
    steps.push({
      num: 15, title: 'Defense drill',
      point: 'You understand the architecture when you can answer these aloud, without notes, in two sentences each.',
      refs: 'Deck p. 22.',
      idea: ['Answer each question aloud first. Then show the model answer and mark yourself. Cards you mark “Not yet” stay open for the next pass.'],
      analogy: '',
      start: [],
      tasks: cards.map(function (c) { return flashTask(next(), c[0], c[1], c[2]); }),
      takeaway: 'Now teach it back: open deck p. 2 and explain the full forward pass aloud in five minutes.',
      notes: [
        { label: 'Confidence', html: 'High that these questions cover the deck’s four committee questions and every step above. Low on what a real committee will ask.' }
      ]
    });
  })();

  return { steps: steps, sol: sol };
}

if (typeof module !== 'undefined' && module.exports) {
  module.exports = { matmul, transpose, dot, colOf, softmaxRow, roundTo, roundVec, roundMat, identity, zerosVec, deepCopy,
    positionalEncoding, layerNormRow, mulberry32, PAPER_BASE, PAPER_BIG, absNet, PRESETS, presetConfig, shapeOf,
    validateConfig, chain, solve, isNice, makeRandom, evalExpr, fx, fr, intStr, vecStr, fmtValue, closeTo, checkGrid, buildSteps };
}
