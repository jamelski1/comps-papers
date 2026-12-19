// GraphSAGE Lab core: Hamilton, Ying and Leskovec (2017) on a toy citation graph.
// The same 12-node graph and the same weight matrices as the companion notebook
// (graphsage.ipynb), so the machinery matches exactly. Neighbor samples are drawn
// fresh at run time, as they are in the real algorithm, so sampled subsets differ
// from run to run. Plain JavaScript, no dependencies. Works in the browser and
// in Node for testing.

// Node features: [machine learning, biology, statistics]. Nodes 0-5 are ML papers,
// nodes 6-11 are Bio papers. Labels: 0 = ML, 1 = Bio.
const NAMES = ["Attention Nets", "Deep CNNs", "Graph Kernels", "Random Forests",
  "Word Vectors", "Bandit Theory", "Protein Folding", "Gene Networks",
  "Cell Imaging", "Drug Response", "Genome Assembly", "Clinical Trials"];
const LABELS = [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1];
const H0 = [
  [0.90, 0.10, 0.60], [0.80, 0.00, 0.50], [0.70, 0.20, 0.80], [0.60, 0.30, 0.70],
  [0.85, 0.15, 0.40], [0.50, 0.10, 0.90], [0.10, 0.90, 0.30], [0.20, 0.85, 0.40],
  [0.30, 0.70, 0.20], [0.15, 0.80, 0.50], [0.25, 0.75, 0.60], [0.20, 0.60, 0.80],
];
const EDGES = [[0,1],[0,2],[0,4],[1,2],[1,3],[1,4],[2,3],[2,5],[3,5],
  [6,7],[6,8],[6,9],[7,8],[7,10],[8,9],[9,10],[9,11],[10,11],[5,11]];

const NEIGHBORS = (() => {
  const n = H0.map(() => []);
  for (const [a, b] of EDGES) { n[a].push(b); n[b].push(a); }
  n.forEach(a => a.sort((x, y) => x - y));
  return n;
})();

// The new node for the inductive moment: mixed features, cites three Bio papers.
const NEW_NODE = { name: "Transformers for Proteins", features: [0.50, 0.60, 0.40], nbrs: [6, 7, 9], label: 1 };

// Weight matrices, identical to the notebook. W1 maps the 6 glued numbers
// (own 3 + neighborhood 3) to 4. W2 maps the 8 glued numbers at layer 2 to 4.
// WP is the little network inside the pooling aggregator.
const W1 = [[0.351,0.484,0.227,-0.051],[0.145,-0.096,0.377,0.953],[0.129,0.071,0.57,0.511],
  [0.397,-0.069,0.337,0.663],[-0.255,0.144,-0.506,-0.23],[-0.479,0.244,-0.22,0.472]];
const W2 = [[0.421,0.266,-0.783,0.108],[0.328,0.401,-0.339,0.135],[-0.09,-0.014,0.827,-0.013],
  [0.335,0.748,0.087,0.3],[0.4,0.379,-0.201,0.384],[0.961,-0.346,0.737,0.404],
  [0.061,1.25,0.693,-0.19],[0.384,0.61,0.265,0.657]];
const WP = [[0.001,0.179,-0.164],[-0.534,0.273,-0.595],[0.036,0.804,-0.295]];

// ---- Small vector helpers (vectors are plain arrays) ----
function dot(a, b) { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; }
function vecLength(a) { return Math.sqrt(dot(a, a)); }
function normalizeVec(a) { const n = vecLength(a); return n === 0 ? a.slice() : a.map(x => x / n); }
function matVec(vec, M) { // vec (length r) times matrix M (r x c) -> length c
  const out = new Array(M[0].length).fill(0);
  for (let i = 0; i < vec.length; i++) for (let j = 0; j < M[0].length; j++) out[j] += vec[i] * M[i][j];
  return out;
}
function reluVec(a) { return a.map(x => Math.max(0, x)); }
function meanVec(vecs) {
  const out = new Array(vecs[0].length).fill(0);
  for (const v of vecs) for (let i = 0; i < out.length; i++) out[i] += v[i] / vecs.length;
  return out;
}
function dist(a, b) { let s = 0; for (let i = 0; i < a.length; i++) s += (a[i] - b[i]) * (a[i] - b[i]); return Math.sqrt(s); }

// A small seeded RNG (mulberry32) so a page load is reproducible.
function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// Draw exactly S neighbors uniformly; with replacement if degree < S (the paper's rule).
function sampleNeighbors(nbrs, S, rand) {
  const out = [];
  if (nbrs.length >= S) {
    const pool = nbrs.slice();
    for (let i = 0; i < S; i++) {
      const k = Math.floor(rand() * pool.length);
      out.push(pool.splice(k, 1)[0]);
    }
  } else {
    for (let i = 0; i < S; i++) out.push(nbrs[Math.floor(rand() * nbrs.length)]);
  }
  return out;
}

// Aggregators. Each takes the neighbor vectors (in drawn order) and returns one vector.
// kind: 'mean' | 'pool' | 'lstm' | 'gcn' is handled at the layer level, not here.
// 'lstm' here is a teaching stand-in: a position-weighted average where earlier
// inputs weigh more. A real LSTM has learned gates; what matters for the paper's
// argument is only that the stand-in, like an LSTM, changes when the order changes.
function aggregate(kind, vecs) {
  if (!vecs.length) return [0, 0, 0];
  if (kind === 'pool') {
    const t = vecs.map(v => reluVec(matVec(v, WP)));
    const out = new Array(t[0].length).fill(-Infinity);
    for (const v of t) for (let i = 0; i < out.length; i++) out[i] = Math.max(out[i], v[i]);
    return out;
  }
  if (kind === 'lstm') {
    const out = new Array(vecs[0].length).fill(0);
    let wsum = 0;
    vecs.forEach((v, i) => { const w = Math.pow(0.5, i); wsum += w; for (let j = 0; j < out.length; j++) out[j] += w * v[j]; });
    return out.map(x => x / wsum);
  }
  return meanVec(vecs); // 'mean'
}

// One GraphSAGE update for a single node: aggregate sampled neighbors, concat with
// the node's own current vector, transform by W, ReLU, normalize. Returns the new
// vector plus the sample used. For kind 'gcn', the node's own vector is averaged in
// with the neighbors and there is no concatenation; W must then be WP-shaped for
// layer 1, which is why the lab only offers GCN at the aggregate step for comparison
// of the neighborhood vector itself.
function sageUpdate(ownVec, nbrVecs, W) {
  const neigh = meanVec(nbrVecs);
  const joined = ownVec.concat(neigh);
  return normalizeVec(reluVec(matVec(joined, W)));
}

// Full layer for every node with the mean aggregator (used for hop-2 context).
function layerAll(h, neighbors, S, W, rand) {
  return h.map((row, v) => sageUpdate(row, sampleNeighbors(neighbors[v], S, rand).map(u => h[u]), W));
}

// Embeddings for all 12 known nodes at the lab's fixed settings (mean, S1=3, S2=2).
function computeAll() {
  const h1 = layerAll(H0, NEIGHBORS, 3, W1, mulberry32(42));
  const z = layerAll(h1, NEIGHBORS, 2, W2, mulberry32(123));
  return { h1, z };
}

function centroid(z, label) {
  return meanVec(z.filter((_, i) => LABELS[i] === label));
}

// The inductive moment: embed the new node with the SAME W1 and W2 and the
// neighbors' existing h1 vectors. Nothing is retrained.
function embedNewNode(h1) {
  const rand = mulberry32(7);
  const s1 = sampleNeighbors(NEW_NODE.nbrs, 3, rand);
  const h1n = sageUpdate(NEW_NODE.features, s1.map(u => H0[u]), W1);
  const s2 = sampleNeighbors(NEW_NODE.nbrs, 2, rand);
  const neighH1 = meanVec(s2.map(u => h1[u]));
  const zn = normalizeVec(reluVec(matVec(h1n.concat(neighH1), W2)));
  return { h1n, zn, s1, s2 };
}

if (typeof module !== 'undefined' && module.exports) {
  module.exports = { NAMES, LABELS, H0, EDGES, NEIGHBORS, NEW_NODE, W1, W2, WP,
    sampleNeighbors, aggregate, sageUpdate, layerAll, computeAll, centroid, embedNewNode, mulberry32, dist };
}
