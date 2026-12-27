// Word2Vec Lab core: Mikolov et al. (2013) skip-gram with negative sampling
// on a toy corpus. The corpus, the seed, and the trained embeddings are the
// same ones as the companion notebook (word2vec.ipynb): 20 hand-written
// sentences, a 25-word vocabulary, 10-number embeddings, seed 3, window 2,
// k = 5 negative samples. The embeddings below are the notebook's final
// vectors, rounded to 6 decimals. Plain JavaScript, no dependencies.
// Works in the browser and in Node for testing.

const SENTENCES = [
  "king man crown royal he",
  "queen woman crown royal she",
  "prince boy crown royal he",
  "princess girl crown royal she",
  "father man home family he son",
  "mother woman home family she daughter",
  "son boy home family he father",
  "daughter girl home family she mother",
  "dog puppy bark pet",
  "cat kitten meow pet",
  "pet puppy dog bark",
  "pet kitten cat meow",
  "king queen crown royal",
  "man woman home family",
  "boy girl home family",
  "prince princess crown royal",
  "father mother home family",
  "son daughter home family",
  "dog cat pet home",
  "puppy kitten pet home"
];
const WORDS = ["bark", "boy", "cat", "crown", "daughter", "dog", "family", "father", "girl", "he", "home", "king", "kitten", "man", "meow", "mother", "pet", "prince", "princess", "puppy", "queen", "royal", "she", "son", "woman"];
// A rough grouping, only for coloring the scatter plot.
const GROUPS = {"bark": "animal", "boy": "family", "cat": "animal", "crown": "royal", "daughter": "family", "dog": "animal", "family": "family", "father": "family", "girl": "family", "he": "family", "home": "family", "king": "royal", "kitten": "animal", "man": "family", "meow": "animal", "mother": "family", "pet": "animal", "prince": "royal", "princess": "royal", "puppy": "animal", "queen": "royal", "royal": "royal", "she": "family", "son": "family", "woman": "family"};
// Final embedding for each word, in WORDS order. During training each word
// has two vectors, one for when it is the center word and one for when it is
// the context word; the notebook averages the two, and so does this lab.
const EMBEDDINGS = [
  [0.470901, -0.432164, 0.176796, -0.259031, 0.374449, 0.283997, -0.951863, -0.581396, 1.020332, 0.933836],
  [0.262809, -0.056437, 0.036523, 0.119973, -0.169497, -0.267122, 0.348989, -0.235713, -0.365931, -0.311570],
  [-0.292514, 0.244161, 0.461237, 0.584270, 0.830985, 0.242196, -0.335650, 0.408548, 0.781494, 0.755526],
  [0.614922, 0.737974, -0.437043, 0.432332, -0.968756, -0.291815, -0.343691, 0.420372, -0.646301, -0.909618],
  [-0.374228, -0.372762, 0.185968, -0.422291, 0.533300, -0.141814, 0.875739, -0.486431, -0.547383, -0.036822],
  [0.128833, -0.187919, -0.317793, 0.132194, 0.514573, -0.064190, -0.821432, -0.423861, 1.159096, 0.799629],
  [-0.605017, -0.716136, 0.139815, -0.432685, -0.021944, -0.348807, 0.940690, -0.208724, -0.858004, 0.001627],
  [-0.338417, -0.671398, 0.028744, -0.675240, -0.208773, -0.275309, 0.642283, 0.123819, -0.461814, -0.148568],
  [0.321067, -0.036850, 0.219693, 0.108216, -0.193949, -0.179898, 0.488603, -0.883046, -0.311168, -0.345291],
  [-0.058248, -0.475458, -0.447798, 0.175343, -0.648932, -0.532090, 0.650544, 0.172414, -0.267751, -0.264100],
  [-0.676781, -0.470937, 0.311664, -0.421362, 0.400852, 0.007144, 0.580861, 0.007473, -0.546517, 0.528455],
  [0.568907, 0.761956, -0.318179, -0.285596, -0.671348, 0.222622, -0.350701, 0.266779, -0.113442, -0.929244],
  [-0.622882, 0.297036, 0.148865, 0.556597, 0.862564, 0.190000, -0.599179, 0.386685, 0.892430, 0.723806],
  [0.139933, 0.121046, 0.248084, -0.484979, -0.252501, 0.137727, 0.255791, 0.301323, -0.498191, -0.566437],
  [-0.285576, 0.567916, 0.462954, 0.609389, 0.715229, 0.180571, -0.575606, 0.612002, 0.938166, 0.478322],
  [-0.363231, -0.644056, 0.486193, -0.440487, -0.010868, 0.199462, 0.777026, 0.318396, -0.522264, -0.117621],
  [-0.174455, 0.006768, 0.039123, 0.365934, 0.825509, 0.441444, -0.995647, 0.097312, 1.052266, 0.792599],
  [0.734625, 0.633330, 0.186020, 0.186358, -0.221990, 0.148402, -0.056059, 0.049872, -0.234724, -0.076847],
  [0.985904, 0.658439, -0.090092, 0.398994, -0.527292, -0.048743, -0.186522, -0.066606, -0.226462, -0.296787],
  [-0.040582, -0.080880, -0.449002, -0.279010, 0.604793, 0.199947, -0.947454, -0.440658, 1.233596, 0.653390],
  [0.602186, 0.751817, -0.069033, -0.016407, -0.778251, 0.302952, -0.206152, 0.713405, -0.372325, -0.530238],
  [0.312038, 0.351055, -0.352815, 0.620082, -0.952118, -0.362302, 0.004066, 0.287311, -0.386086, -0.771354],
  [-0.492702, -0.260367, -0.346357, 0.145599, -0.365550, -0.206089, 0.566371, -0.066241, -0.344973, -0.313215],
  [-0.482853, -0.590882, -0.367225, -0.302701, -0.008478, -0.379758, 0.648346, -0.319224, -0.586936, 0.028133],
  [0.115157, 0.047828, 0.641299, -0.156367, -0.290515, 0.120576, 0.451767, 0.696776, -0.900295, -0.242911]
];
const INDEX = {};
WORDS.forEach((w, i) => { INDEX[w] = i; });

function dot(a, b) { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; }
function vecLength(a) { return Math.sqrt(dot(a, a)); }
function cosine(a, b) { return dot(a, b) / (vecLength(a) * vecLength(b)); }

// Rank every word by cosine similarity to a query vector, skipping excluded
// words. Returns [{word, score}, ...] best first.
function rankByVector(query, exclude) {
  const skip = new Set(exclude || []);
  return WORDS
    .map((word, i) => ({ word, score: cosine(query, EMBEDDINGS[i]) }))
    .filter(r => !skip.has(r.word))
    .sort((x, y) => y.score - x.score);
}
function neighbors(word, n) {
  return rankByVector(EMBEDDINGS[INDEX[word]], [word]).slice(0, n || 5);
}
// The analogy a - b + c, with the three input words excluded from the
// search, exactly as the paper scores it.
function analogy(a, b, c, n) {
  const q = EMBEDDINGS[INDEX[a]].map((x, i) =>
    x - EMBEDDINGS[INDEX[b]][i] + EMBEDDINGS[INDEX[c]][i]);
  return rankByVector(q, [a, b, c]).slice(0, n || 5);
}

// Project the 10-number embeddings down to 2 numbers for the scatter plot,
// using PCA: find the direction of greatest spread, then the next one at
// right angles to it, by power iteration. Deterministic, sign fixed so the
// largest component of each direction is positive.
function pca2() {
  const d = EMBEDDINGS[0].length;
  const mean = new Array(d).fill(0);
  EMBEDDINGS.forEach(v => v.forEach((x, i) => { mean[i] += x / EMBEDDINGS.length; }));
  const X = EMBEDDINGS.map(v => v.map((x, i) => x - mean[i]));
  function topDirection(deflate) {
    let v = new Array(d).fill(0).map((_, i) => (i === 0 ? 1 : 0.1));
    for (let iter = 0; iter < 200; iter++) {
      const scores = X.map(row => dot(row, v));
      const next = new Array(d).fill(0);
      X.forEach((row, r) => row.forEach((x, i) => { next[i] += x * scores[r]; }));
      if (deflate) {
        const overlap = dot(next, deflate);
        for (let i = 0; i < d; i++) next[i] -= overlap * deflate[i];
      }
      const len = vecLength(next);
      v = next.map(x => x / len);
    }
    const biggest = v.reduce((m, x) => Math.abs(x) > Math.abs(m) ? x : m, 0);
    return biggest < 0 ? v.map(x => -x) : v;
  }
  const pc1 = topDirection(null);
  const pc2 = topDirection(pc1);
  return X.map(row => [dot(row, pc1), dot(row, pc2)]);
}

if (typeof module !== 'undefined' && module.exports) {
  module.exports = { SENTENCES, WORDS, GROUPS, EMBEDDINGS, INDEX,
    dot, cosine, rankByVector, neighbors, analogy, pca2 };
}
