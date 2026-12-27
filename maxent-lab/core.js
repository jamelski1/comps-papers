// Maximum Entropy Lab core: Berger, Della Pietra and Della Pietra (1996) on a
// toy translation problem. The same 12 examples and the same three features as
// the companion notebook (maximum-entropy.ipynb), so the numbers match exactly:
// empirical expectations 0.500, 1/3, 1/3; trained weights 0, log 3, log 3;
// conditional entropy falls from 1 bit to about 0.874 bits. Plain JavaScript,
// no dependencies. Works in the browser and in Node for testing.

// Each example: a context x (two yes-or-no clues about the words near "in")
// and the answer y the expert chose. y = 1 means dans, y = 0 means pendant.
// time = 1 when a time word (weeks, month, year) is nearby, which favors
// pendant ("in three weeks"). place = 1 when a place word (house, city) is
// nearby, which favors dans ("in the house").
const EXAMPLES = [
  { time: 1, place: 0, y: 0 }, { time: 1, place: 0, y: 0 },
  { time: 1, place: 0, y: 0 }, { time: 1, place: 0, y: 1 },
  { time: 0, place: 1, y: 1 }, { time: 0, place: 1, y: 1 },
  { time: 0, place: 1, y: 1 }, { time: 0, place: 1, y: 0 },
  { time: 0, place: 0, y: 1 }, { time: 0, place: 0, y: 0 },
  { time: 1, place: 1, y: 1 }, { time: 1, place: 1, y: 0 },
];

// The three features. A feature is a yes-or-no question about the context and
// a candidate answer together, f(x, y) in {0, 1}, exactly as in the paper.
const FEATURE_NAMES = [
  "f0: y = dans",
  "f1: y = pendant and time word nearby",
  "f2: y = dans and place word nearby",
];

function features(x, y) {
  return [
    y === 1 ? 1 : 0,
    (y === 0 && x.time === 1) ? 1 : 0,
    (y === 1 && x.place === 1) ? 1 : 0,
  ];
}

// Empirical expectation of each feature: its average over the training data,
// how often it actually fired. Here: [0.5, 1/3, 1/3].
function empiricalExpectations() {
  const out = [0, 0, 0];
  for (const ex of EXAMPLES) {
    const f = features(ex, ex.y);
    for (let i = 0; i < 3; i++) out[i] += f[i] / EXAMPLES.length;
  }
  return out;
}

// The log-linear model: p(y|x) is proportional to exp(sum_i lambda_i f_i(x,y)).
// Returns [p(pendant|x), p(dans|x)].
function probs(x, lam) {
  const score = [0, 1].map(y => {
    const f = features(x, y);
    return lam[0] * f[0] + lam[1] * f[1] + lam[2] * f[2];
  });
  const m = Math.max(score[0], score[1]);
  const e0 = Math.exp(score[0] - m), e1 = Math.exp(score[1] - m);
  return [e0 / (e0 + e1), e1 / (e0 + e1)];
}

// Model expectation of each feature: the same average as the empirical one,
// but with each example's answer weighted by the model's probabilities
// instead of the observed answer. A constraint holds when the two match.
function modelExpectations(lam) {
  const out = [0, 0, 0];
  for (const ex of EXAMPLES) {
    const p = probs(ex, lam);
    for (const y of [0, 1]) {
      const f = features(ex, y);
      for (let i = 0; i < 3; i++) out[i] += p[y] * f[i] / EXAMPLES.length;
    }
  }
  return out;
}

// Average log-likelihood per example, in bits. The paper reports L(p) in bits
// per event, and feature selection is driven by gains in this number.
function logLikelihoodBits(lam) {
  let s = 0;
  for (const ex of EXAMPLES) s += Math.log2(probs(ex, lam)[ex.y]);
  return s / EXAMPLES.length;
}

// Conditional entropy H(p) in bits, averaged over the training contexts:
// -sum_x freq(x) sum_y p(y|x) log2 p(y|x). 1 bit at the uniform start.
function conditionalEntropyBits(lam) {
  let s = 0;
  for (const ex of EXAMPLES) {
    for (const p of probs(ex, lam)) if (p > 0) s -= p * Math.log2(p);
  }
  return s / EXAMPLES.length;
}

// One gradient-ascent step. The gradient of the log-likelihood with respect
// to lambda_i is exactly empirical expectation minus model expectation, so a
// step moves every weight toward closing its constraint gap.
function gradientStep(lam, lr) {
  const emp = empiricalExpectations();
  const mod = modelExpectations(lam);
  return lam.map((w, i) => w + lr * (emp[i] - mod[i]));
}

// Train from the uniform model (all weights zero), as in the notebook:
// learning rate 1.0, 300 steps. Lands on [0, log 3, log 3].
function train(steps, lr) {
  let lam = [0, 0, 0];
  const n = steps === undefined ? 300 : steps;
  const rate = lr === undefined ? 1.0 : lr;
  for (let i = 0; i < n; i++) lam = gradientStep(lam, rate);
  return lam;
}

if (typeof module !== 'undefined' && module.exports) {
  module.exports = { EXAMPLES, FEATURE_NAMES, features, empiricalExpectations,
    probs, modelExpectations, logLikelihoodBits, conditionalEntropyBits,
    gradientStep, train };
}
