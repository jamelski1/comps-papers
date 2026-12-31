// Attention Lab core: Vaswani et al. (2017), "Attention Is All You
// Need," on the same toy and the same numbers as the companion
// notebook (attention-is-all-you-need.ipynb). Four tokens, "the cat
// sat down," embedding dimension d_model = 4, one attention head
// with d_k = d_v = 2. Queries, keys, and values come from explicit
// projection matrices, so every number can be checked by hand.
// Headline: the "sat" row of attention weights is
// [0.1228, 0.5052, 0.2491, 0.1228], mostly looking at "cat," and
// its output vector is [0.6176, 2.1333].
// Plain JavaScript, no dependencies. Works in the browser and in Node.

const TOKENS = ['the', 'cat', 'sat', 'down'];
const D_MODEL = 4;
const D_K = 2;

// Token embeddings, one row per token.
const X = [
  [1, 0, 0, 0],   // the
  [0, 2, 0, 1],   // cat
  [1, 1, 0, 0],   // sat
  [0, 0, 2, 1]    // down
];

// Projection matrices, each 4 x 2. In the paper these are learned;
// here they are fixed small integers so the arithmetic is visible.
const WQ = [[1, 0], [0, 1], [1, 0], [0, 0]];
const WK = [[0, 1], [1, 0], [0, 0], [1, 0]];
const WV = [[1, 0], [0, 1], [1, 1], [0, 1]];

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

// Q: what each token is looking for. K: what each token advertises.
// V: what each token hands over if attended to.
function queries() { return matmul(X, WQ); }
function keys() { return matmul(X, WK); }
function values() { return matmul(X, WV); }

// Raw match scores Q K^T: entry (i, j) is how well token i's query
// matches token j's key, a plain dot product.
function scores() { return matmul(queries(), transpose(keys())); }

function softmaxRow(row) {
  const m = Math.max.apply(null, row);
  const exps = row.map(function (v) { return Math.exp(v - m); });
  const total = exps.reduce(function (a, b) { return a + b; }, 0);
  return exps.map(function (v) { return v / total; });
}

// Scaled dot-product attention weights. Options:
//   scale: divide scores by sqrt(d_k) before softmax (the paper's
//     move; without it, large dot products saturate the softmax).
//   causal: decoder mask; position i may only attend to positions
//     j <= i, so it cannot peek at the future.
function weights(opts) {
  const o = opts || {};
  const scale = o.scale !== false;
  const causal = o.causal === true;
  const S = scores();
  return S.map(function (row, i) {
    const adjusted = row.map(function (v, j) {
      let s = scale ? v / Math.sqrt(D_K) : v;
      if (causal && j > i) s = -1e9;
      return s;
    });
    return softmaxRow(adjusted);
  });
}

// Output rows: each token's new representation is the weighted sum
// of all value vectors, weights from its own attention row.
function outputs(opts) { return matmul(weights(opts), values()); }

// Permutation check: without positional encoding, attention is
// permutation equivariant. Shuffle the tokens and the outputs
// shuffle identically; the model cannot tell word order at all.
function permutedOutputs(perm) {
  const Q = queries(), K = keys(), V = values();
  const pick = function (M) { return perm.map(function (i) { return M[i]; }); };
  const S = matmul(pick(Q), transpose(pick(K)));
  const W = S.map(function (row) {
    return softmaxRow(row.map(function (v) { return v / Math.sqrt(D_K); }));
  });
  return matmul(W, pick(V));
}

// Sinusoidal positional encoding for one position, dimension d:
// PE(pos, 2i) = sin(pos / 10000^(2i/d)), PE(pos, 2i+1) = cos(...).
// Added to the embedding so order information enters the model.
function positionalEncoding(pos, d) {
  const pe = [];
  for (let j = 0; j < d; j++) {
    const i = Math.floor(j / 2);
    const angle = pos / Math.pow(10000, (2 * i) / d);
    pe.push(j % 2 === 0 ? Math.sin(angle) : Math.cos(angle));
  }
  return pe;
}

// Paper-scale arithmetic, base model: d_model = 512, h = 8 heads,
// d_k = d_v = 64, d_ff = 2048, N = 6 layers.
const BASE = { dModel: 512, heads: 8, dK: 64, dFF: 2048, layers: 6 };
// One head's Q projection: d_model x d_k. All 8 heads together:
// 512 x 512, the same as one big head. Multi-head is free in
// parameters; it buys several different attention patterns.
function headParams() { return BASE.dModel * BASE.dK; }
function allHeadsParams() { return BASE.heads * headParams(); }
function attentionParamsPerLayer() {
  // W^Q, W^K, W^V across all heads, plus output projection W^O.
  return 4 * BASE.dModel * BASE.dModel;
}
function ffnParamsPerLayer() { return 2 * BASE.dModel * BASE.dFF; }

// What lives in memory: parameters are permanent and learned;
// activations are temporary values computed for one sentence.
// These counts keep the real base model and the deep-walkthrough
// toy side by side. The toy feed-forward width applies the paper's
// same fourfold widening (d_ff = 4 x d_model) at toy scale.
const TOY = { words: 2, dModel: 4, heads: 2, dK: 2, dFF: 16 };
function memoryCounts() {
  function counts(cfg) {
    const headSliceParams = cfg.dModel * cfg.dK;
    const projectionParams = cfg.heads * headSliceParams;
    const ffnMatrixParams = cfg.dModel * cfg.dFF;
    return {
      dModel: cfg.dModel,
      heads: cfg.heads,
      dK: cfg.dK,
      dFF: cfg.dFF,
      headSliceParams: headSliceParams,
      projectionParams: projectionParams,
      attentionBlockParams: 4 * projectionParams,
      ffnMatrixParams: ffnMatrixParams,
      ffnParams: 2 * ffnMatrixParams,
      layerNormParams: 2 * cfg.dModel
    };
  }
  const real = counts(BASE);
  real.encoderLayers = BASE.layers;
  real.decoderLayers = BASE.layers;
  const toy = counts(TOY);
  toy.words = TOY.words;
  return { real: real, toy: toy };
}

// Deep walkthrough: the paper's real setup shrunk to a toy you can
// see whole. Real: d_model = 512, h = 8 heads, d_k = d_v = 64.
// Toy: 2 words ("cat", "sat"), d_model = 4, h = 2 heads,
// d_k = d_v = 2. Each head does not chop the 4-number vector into
// pieces; it multiplies by learned projection matrices that shrink
// 4 to 2, exactly as the paper shrinks 512 to 64. Every number in
// the walkthrough section is computed here from these matrices.
const DEEP_TOKENS = ['cat', 'sat'];
const DEEP_X = [
  [1, 0, 1, 0],   // cat
  [0, 1, 0, 1]    // sat
];
// Head 1 projections, each 4 x 2.
const DEEP_W1Q = [[0.5, 0], [0, 0.5], [0.5, 0], [0, 0.5]];
const DEEP_W1K = [[1, 0], [0, 1], [1, 0], [0, 1]];
const DEEP_W1V = [[1, 0], [0, 1], [1, 0], [0, 1]];
// Head 2 projections, each 4 x 2, chosen so head 2 blends both
// words equally: different learned matrices, different relationship.
const DEEP_W2Q = [[0.5, 0.5], [0.5, 0.5], [0.5, 0.5], [0.5, 0.5]];
const DEEP_W2K = [[0.5, 0], [0.5, 0], [0.5, 0], [0.5, 0]];
const DEEP_W2V = [[0.5, 0], [0, 0.5], [0.5, 0], [0, 0.5]];
// Output projection, 4 x 4 here, 512 x 512 in the paper. Mixes the
// concatenated heads back to d_model so layers can stack.
const DEEP_WO = [[1, 0, 0.5, 0], [0, 1, 0, 0.5],
                 [0.5, 0, 1, 0], [0, 0.5, 0, 1]];

// One head end to end: project, score, scale, softmax, weighted sum.
// causal applies the decoder mask (position i cannot see j > i).
function deepHead(WQh, WKh, WVh, causal) {
  const Q = matmul(DEEP_X, WQh);
  const K = matmul(DEEP_X, WKh);
  const V = matmul(DEEP_X, WVh);
  const rawScores = matmul(Q, transpose(K));
  const scaledScores = rawScores.map(function (row, i) {
    return row.map(function (v, j) {
      if (causal && j > i) return -Infinity;
      return v / Math.sqrt(2);
    });
  });
  const W = scaledScores.map(softmaxRow);
  const out = matmul(W, V);
  return { Q: Q, K: K, V: V, rawScores: rawScores,
           scaledScores: scaledScores, weights: W, out: out };
}

function deepWalkthrough() {
  const head1 = deepHead(DEEP_W1Q, DEEP_W1K, DEEP_W1V, false);
  const head2 = deepHead(DEEP_W2Q, DEEP_W2K, DEEP_W2V, false);
  const head1Masked = deepHead(DEEP_W1Q, DEEP_W1K, DEEP_W1V, true);
  const concat = head1.out.map(function (row, i) {
    return row.concat(head2.out[i]);
  });
  const finalOut = matmul(concat, DEEP_WO);
  // Head 2's 50/50 chain, cat's row: both scaled scores are the
  // same number, so both exponentials are the same number, and
  // each weight is that number over twice itself, exactly 0.5.
  const head2Scaled = head2.scaledScores[0][0];
  const head2Exp = Math.exp(head2Scaled);
  const head2Chain = { scaledScore: head2Scaled, expScaled: head2Exp,
    expTotal: head2Exp + Math.exp(head2.scaledScores[0][1]) };
  return { head1: head1, head2: head2, head1Masked: head1Masked,
           concat: concat, finalOut: finalOut, head2Chain: head2Chain };
}

if (typeof module !== 'undefined' && module.exports) {
  module.exports = { TOKENS, D_MODEL, D_K, X, WQ, WK, WV, matmul,
    transpose, queries, keys, values, scores, softmaxRow, weights,
    outputs, permutedOutputs, positionalEncoding, BASE, headParams,
    allHeadsParams, attentionParamsPerLayer, ffnParamsPerLayer,
    TOY, memoryCounts,
    DEEP_TOKENS, DEEP_X, DEEP_W1Q, DEEP_W1K, DEEP_W1V, DEEP_W2Q,
    DEEP_W2K, DEEP_W2V, DEEP_WO, deepHead, deepWalkthrough };
}
