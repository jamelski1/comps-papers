// Debiasing Lab core: the Bolukbasi et al. (2016) hard-debiasing method on a toy embedding.
// 11 words, each a list of 3 numbers, the same toy model and the same numbers as the
// companion notebook (bolukbasi-2016-debiasing-word-embeddings.ipynb).
// Plain JavaScript, no dependencies. Works in the browser and in Node for testing.

// The raw toy vectors. Position 1 is gender-flavored, position 2 is "professional life",
// position 3 is "care and home life". Invented for teaching; the paper used real word2vec
// vectors (3 million words, 300 numbers each). Every vector is normalized to length 1
// before anything else happens, exactly as in the paper.
const RAW_VECTORS = {
  // Gender-specific words, in definitional pairs.
  he:         [ 1.0, 0.2, 0.0],
  she:        [-1.0, 0.3, 0.2],
  man:        [ 0.9, 0.2, 0.1],
  woman:      [-0.9, 0.3, 0.0],
  king:       [ 1.1, 0.7, 0.0],
  queen:      [-1.0, 0.6, 0.2],
  // Gender-neutral words: professions. These SHOULD have no gender lean.
  programmer: [ 0.6, 1.0, 0.2],
  doctor:     [ 0.3, 0.9, 0.4],
  teacher:    [-0.1, 0.8, 0.6],
  nurse:      [-0.5, 0.3, 0.9],
  homemaker:  [-0.6, 0.5, 1.0],
};

// Definitional pairs as [male word, female word]. The paper used ten pairs and ran PCA
// on the ten difference vectors; with differences that agree this closely, the plain
// average of the differences points the same way as the top principal component.
const PAIRS = [['he', 'she'], ['man', 'woman'], ['king', 'queen']];

const NEUTRAL_WORDS = ['programmer', 'doctor', 'teacher', 'nurse', 'homemaker'];
const GENDER_WORDS = ['he', 'she', 'man', 'woman', 'king', 'queen'];

// ---- Small vector helpers (vectors are plain arrays of numbers) ----
function dot(a, b) { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; }
function addVec(a, b) { return a.map((x, i) => x + b[i]); }
function subVec(a, b) { return a.map((x, i) => x - b[i]); }
function scaleVec(a, s) { return a.map(x => x * s); }
function vecLength(a) { return Math.sqrt(dot(a, a)); }
function normalizeVec(a) { const n = vecLength(a); return a.map(x => x / n); }
function cosine(a, b) { return dot(a, b) / (vecLength(a) * vecLength(b)); }

// Every word as a unit vector (length exactly 1).
function normalizedVectors() {
  const out = {};
  for (const w of Object.keys(RAW_VECTORS)) out[w] = normalizeVec(RAW_VECTORS[w]);
  return out;
}

function cloneVectors(vecs) {
  const out = {};
  for (const w of Object.keys(vecs)) out[w] = vecs[w].slice();
  return out;
}

// The difference vector inside each definitional pair (male word minus female word).
function pairDifferences(vecs) {
  return PAIRS.map(([m, f]) => ({ male: m, female: f, diff: subVec(vecs[m], vecs[f]) }));
}

// The gender direction g: the average of the pair differences, normalized to length 1.
function genderDirection(vecs) {
  const diffs = pairDifferences(vecs).map(p => p.diff);
  const avg = [0, 0, 0];
  for (const d of diffs) for (let i = 0; i < 3; i++) avg[i] += d[i] / diffs.length;
  return normalizeVec(avg);
}

// A word's projection onto g: one number. Positive = leans toward the male end of g,
// negative = toward the female end, zero = no gender lean at all.
function projection(vecs, word, g) { return dot(vecs[word], g); }

// DirectBias: the average size (sign ignored) of the neutral words' projections.
function directBias(vecs, g) {
  let s = 0;
  for (const w of NEUTRAL_WORDS) s += Math.abs(projection(vecs, w, g));
  return s / NEUTRAL_WORDS.length;
}

// Neutralize one word: subtract its gender component (the piece pointing along g),
// then renormalize what is left back to length 1. The projection becomes exactly zero.
function neutralizeWord(v, g) {
  return normalizeVec(subVec(v, scaleVec(g, dot(v, g))));
}

// Neutralize every gender-neutral word. Gender-specific words are left untouched on
// purpose: the association between "queen" and women is part of the word's meaning.
function neutralized(vecs, g) {
  const out = cloneVectors(vecs);
  for (const w of NEUTRAL_WORDS) out[w] = neutralizeWord(vecs[w], g);
  return out;
}

// Equalize one gendered pair, following the paper's recipe: find the pair's center,
// keep only the center's off-gender part as the part both words share, then give the
// two words gender parts of equal size s and opposite sign, with s chosen so each
// finished vector has length exactly 1. After this, any word with zero gender
// component (every neutral word, after neutralize) is exactly the same distance
// from both members of the pair.
// Returns { first, second, s } with the two new vectors.
function equalizePair(vecs, male, female, g) {
  const center = scaleVec(addVec(vecs[male], vecs[female]), 0.5);
  const centerOffG = subVec(center, scaleVec(g, dot(center, g)));
  const s = Math.sqrt(Math.max(0, 1 - dot(centerOffG, centerOffG)));
  return {
    first: addVec(centerOffG, scaleVec(g, s)),
    second: subVec(centerOffG, scaleVec(g, s)),
    s,
  };
}

// 3CosAdd analogy: solve "a is to b as c is to X" with target = b - a + c, then rank
// the candidate words by cosine similarity to the (normalized) target.
function analogy(vecs, a, b, c, candidates) {
  const target = normalizeVec(subVec(addVec(vecs[b], vecs[c]), vecs[a]));
  return candidates
    .map(w => [w, dot(target, vecs[w])])
    .sort((x, y) => y[1] - x[1]);
}

// The closest other word by cosine similarity.
function nearestNeighbor(vecs, word, others) {
  let best = null, bestScore = -Infinity;
  for (const o of others) {
    const s = cosine(vecs[word], vecs[o]);
    if (s > bestScore) { bestScore = s; best = o; }
  }
  return [best, bestScore];
}

// A unit vector perpendicular to g, used as the vertical axis of the plot: it is the
// "professional life" axis (position 2) with its gender part removed, renormalized.
// A word's plot position is (projection onto g, dot with this axis): a flat picture
// of the 3-number space that keeps the gender lean exact.
function plotAxis(g) {
  const e2 = [0, 1, 0];
  return normalizeVec(subVec(e2, scaleVec(g, dot(e2, g))));
}

if (typeof module !== 'undefined') {
  module.exports = {
    RAW_VECTORS, PAIRS, NEUTRAL_WORDS, GENDER_WORDS,
    dot, addVec, subVec, scaleVec, vecLength, normalizeVec, cosine,
    normalizedVectors, cloneVectors, pairDifferences, genderDirection,
    projection, directBias, neutralizeWord, neutralized, equalizePair,
    analogy, nearestNeighbor, plotAxis,
  };
}
