// Topics Lab core: Griffiths and Steyvers (2004), latent Dirichlet allocation
// with collapsed Gibbs sampling, on a tiny corpus. The same 8 documents, the
// same vocabulary, the same seed (42), and the same alpha and beta as the
// companion notebook (lda-topics.ipynb), and the same mulberry32 random
// stream, so running 100 sweeps here lands on exactly the notebook's numbers.
// Plain JavaScript, no dependencies. Works in the browser and in Node.

// Vocabulary: 12 words, 4 each from space, cooking, and sports. The model is
// never told those groupings; recovering them is the whole exercise.
const VOCAB = ["orbit", "rocket", "planet", "star",
               "oven", "recipe", "garlic", "sauce",
               "goal", "team", "player", "match"];
const WORD_ID = {};
VOCAB.forEach((w, i) => { WORD_ID[w] = i; });

// 8 short documents, 6 word tokens each. Docs 0-1 are space, 2-3 cooking,
// 4-5 sports, and docs 6-7 are deliberately mixed, because a document in LDA
// is a mixture of topics, not a single class.
const DOCS = [
  ["orbit", "rocket", "planet", "orbit", "star", "rocket"],
  ["planet", "star", "orbit", "planet", "rocket", "star"],
  ["oven", "recipe", "garlic", "oven", "sauce", "recipe"],
  ["garlic", "sauce", "oven", "garlic", "recipe", "sauce"],
  ["goal", "team", "player", "goal", "match", "team"],
  ["player", "match", "goal", "player", "team", "match"],
  ["rocket", "oven", "planet", "garlic", "star", "sauce"],
  ["goal", "orbit", "team", "planet", "match", "star"],
];
const DOC_IDS = DOCS.map(doc => doc.map(w => WORD_ID[w]));

const K = 3;        // number of topics, T in the paper
const V = VOCAB.length;
const ALPHA = 0.1;  // Dirichlet prior on each document's topic mixture theta
const BETA = 0.1;   // Dirichlet prior on each topic's word distribution phi
const SEED = 42;

// A small seeded RNG (mulberry32) so a page load is reproducible and the
// stream matches the notebook's Python copy of the same generator exactly.
function mulberry32(seed) {
  let a = seed >>> 0;
  return function () {
    a |= 0; a = (a + 0x6D2B79F5) | 0;
    let t = Math.imul(a ^ (a >>> 15), 1 | a);
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t;
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

// State: z[d][i] is the topic label currently assigned to token i of document
// d. The three count tables are all the sampler ever looks at:
//   nDocTopic[d][k]  tokens of document d currently labeled topic k
//   nTopicWord[k][w] tokens of word w currently labeled topic k
//   nTopic[k]        tokens labeled topic k overall
// theta and phi have been integrated out (that is what "collapsed" means),
// so the labels and their counts are the entire state.
function createState(seed) {
  const rand = mulberry32(seed === undefined ? SEED : seed);
  const z = DOC_IDS.map(doc => doc.map(() => Math.floor(rand() * K)));
  const state = {
    rand, z,
    nDocTopic: DOCS.map(() => new Array(K).fill(0)),
    nTopicWord: Array.from({ length: K }, () => new Array(V).fill(0)),
    nTopic: new Array(K).fill(0),
    sweeps: 0,       // completed full passes over all 48 tokens
    pointer: 0,      // next token to reassign, flattened doc-major order
    last: null,      // details of the most recent reassignment, for display
  };
  DOC_IDS.forEach((doc, d) => doc.forEach((w, i) => {
    const k = z[d][i];
    state.nDocTopic[d][k]++; state.nTopicWord[k][w]++; state.nTopic[k]++;
  }));
  return state;
}

const TOTAL_TOKENS = DOC_IDS.reduce((s, doc) => s + doc.length, 0);

function tokenAt(pointer) {
  let p = pointer;
  for (let d = 0; d < DOC_IDS.length; d++) {
    if (p < DOC_IDS[d].length) return { d, i: p };
    p -= DOC_IDS[d].length;
  }
  return { d: 0, i: 0 };
}

// The Gibbs conditional for one token, Griffiths and Steyvers Eq. 5 in plain
// form. Temporarily remove the token from every count, then for each topic k:
//
//   score(k) proportional to
//     (tokens of this document already in k, plus alpha)
//     x (tokens of this word already in k, plus beta)
//       / (tokens in k overall, plus V * beta)
//
// The first factor says "this document already likes topic k". The second
// says "topic k already likes this word". (The exact Eq. 5 also divides the
// first factor by the document length minus one plus K * alpha, but that is
// the same for every k, so it cancels when the scores are normalized; the
// notebook shows it anyway.) Counts are restored before returning, so this
// function only looks; stepToken does the actual draw.
function conditional(state, d, i) {
  const w = DOC_IDS[d][i];
  const old = state.z[d][i];
  state.nDocTopic[d][old]--; state.nTopicWord[old][w]--; state.nTopic[old]--;
  const docFactor = [], wordFactor = [], scores = [];
  for (let k = 0; k < K; k++) {
    docFactor.push((state.nDocTopic[d][k] + ALPHA) /
                   (DOC_IDS[d].length - 1 + K * ALPHA));
    wordFactor.push((state.nTopicWord[k][w] + BETA) /
                    (state.nTopic[k] + V * BETA));
    scores.push(docFactor[k] * wordFactor[k]);
  }
  const total = scores.reduce((s, x) => s + x, 0);
  const probs = scores.map(s => s / total);
  const detail = {
    d, i, word: VOCAB[w], old, docFactor, wordFactor, scores, probs,
    nDocTopicMinus: state.nDocTopic[d].slice(),
    nTopicWordMinus: state.nTopicWord.map(row => row[w]),
    nTopicMinus: state.nTopic.slice(),
  };
  state.nDocTopic[d][old]++; state.nTopicWord[old][w]++; state.nTopic[old]++;
  return detail;
}

// Reassign the next token: remove it, draw a new label from the conditional
// probabilities, put it back under the new label, advance the pointer.
function stepToken(state) {
  const { d, i } = tokenAt(state.pointer);
  const detail = conditional(state, d, i);
  const w = DOC_IDS[d][i];
  const old = state.z[d][i];
  state.nDocTopic[d][old]--; state.nTopicWord[old][w]--; state.nTopic[old]--;
  const r = state.rand();
  let cum = 0, chosen = K - 1;
  for (let k = 0; k < K; k++) {
    cum += detail.probs[k];
    if (r < cum) { chosen = k; break; }
  }
  state.z[d][i] = chosen;
  state.nDocTopic[d][chosen]++; state.nTopicWord[chosen][w]++; state.nTopic[chosen]++;
  state.pointer++;
  if (state.pointer >= TOTAL_TOKENS) { state.pointer = 0; state.sweeps++; }
  detail.chosen = chosen;
  detail.draw = r;
  state.last = detail;
  return detail;
}

// One sweep: reassign every one of the 48 tokens once, in order. If the
// pointer is mid-sweep, this finishes that sweep first, then the count of
// completed sweeps is what the notebook reports.
function sweep(state) {
  const target = state.sweeps + 1;
  while (state.sweeps < target) stepToken(state);
  return state;
}

function runSweeps(state, n) {
  for (let s = 0; s < n; s++) sweep(state);
  return state;
}

// phi[k][w]: probability of word w under topic k, read off the counts with
// beta smoothing (the paper's Eq. 6). theta[d][k]: probability of topic k in
// document d, with alpha smoothing (Eq. 7). Neither is ever stored during
// sampling; both are estimates computed from a label sample afterward.
function phi(state) {
  return state.nTopicWord.map((row, k) =>
    row.map(c => (c + BETA) / (state.nTopic[k] + V * BETA)));
}
function theta(state) {
  return state.nDocTopic.map((row, d) =>
    row.map(c => (c + ALPHA) / (DOC_IDS[d].length + K * ALPHA)));
}

// Top n words of each topic. Ties break toward the earlier vocabulary index,
// the same rule the notebook uses, so the lists match word for word.
function topWords(state, n) {
  const p = phi(state);
  return p.map(row => row
    .map((prob, w) => ({ word: VOCAB[w], prob, w }))
    .sort((a, b) => (b.prob - a.prob) || (a.w - b.w))
    .slice(0, n));
}

if (typeof module !== 'undefined' && module.exports) {
  module.exports = { VOCAB, DOCS, DOC_IDS, K, V, ALPHA, BETA, SEED,
    mulberry32, createState, conditional, stepToken, sweep, runSweeps,
    phi, theta, topWords, TOTAL_TOKENS };
}
