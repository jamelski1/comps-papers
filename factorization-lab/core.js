// Factorization Lab core: Koren, Bell and Volinsky (2009) on a toy ratings table.
// The same 5 x 6 ratings table, the same starting factor vectors (seed 7 in the
// notebook), and the same training rule as the companion notebook
// (matrix-factorization.ipynb), so the numbers match: training RMSE 1.567 at the
// start, 0.343 after 100 epochs, held-out Eve/Night Verdict predicted 3.76 (true 4).
// Plain JavaScript, no dependencies. Works in the browser and in Node for testing.

const USERS = ["Ana", "Ben", "Cara", "Dan", "Eve"];
const MOVIES = ["Space Chase", "Laugh Riot", "Quiet River", "Steel Harbor", "Banana Split", "Night Verdict"];
// null means: not rated yet. The holes are the job.
const R = [
  [5,    4,    2,    null, null, 1],
  [5,    4,    1,    5,    null, 2],
  [1,    2,    5,    2,    null, 5],
  [4,    5,    2,    4,    5,    null],
  [null, 1,    4,    null, 2,    4],
];
// One known rating is set aside before training and only revealed at the end.
const HELD = { u: 4, j: 5, truth: 4 };   // Eve, Night Verdict

// Starting factor vectors: numpy default_rng(7).normal(0, 0.1), users first,
// then movies, exactly as the notebook draws them. 2 latent factors.
const INIT_P = [
  [0.00012301533574825743, 0.02987455375084699],
  [-0.027413785536221758, -0.08905918387572742],
  [-0.04546707851717226, -0.09916465549964625],
  [0.006014360259743849, 0.13402152455545335],
  [-0.04922065185513297, -0.062047489981994046],
];
const INIT_Q = [
  [0.04898420501851983, 0.03568870081600608],
  [0.010541424899789856, -0.09304680447082048],
  [-0.0029251822463273493, 0.06953031944582878],
  [-0.1344214547285082, -0.04576157610402182],
  [-0.1901222739800844, -0.1289537739784976],
  [-0.18417350377917324, -0.02350911310746813],
];
// Implicit-feedback item vectors for the SVD++ sketch: default_rng(11).normal(0, 0.1).
const INIT_X = [
  [0.003419276725318417, 0.13597475403099618],
  [0.12247210785859325, -0.05103070767876675],
  [-0.02979695111064471, -0.052738419303342526],
  [0.056972635757196015, -0.00560644390456176],
  [0.07468856162565439, -0.18473247989741096],
  [0.15665487746995208, -0.009643216015562055],
];

const DEFAULTS = { lr: 0.02, lambda: 0.1, epochs: 100, useBias: true };

function isRated(x) { return x !== null && x !== undefined; }
function isHeld(u, j) { return u === HELD.u && j === HELD.j; }

// The 22 ratings the model is allowed to learn from, in row-major order.
function knownEntries() {
  const out = [];
  for (let u = 0; u < USERS.length; u++)
    for (let j = 0; j < MOVIES.length; j++)
      if (isRated(R[u][j]) && !isHeld(u, j)) out.push({ u, j, r: R[u][j] });
  return out;
}
function globalMean() {
  const k = knownEntries();
  return k.reduce((a, e) => a + e.r, 0) / k.length;
}

function createModel(opts) {
  const o = Object.assign({}, DEFAULTS, opts || {});
  return {
    mu: globalMean(),
    P: INIT_P.map(v => v.slice()),
    Q: INIT_Q.map(v => v.slice()),
    bu: USERS.map(() => 0),
    bi: MOVIES.map(() => 0),
    lr: o.lr, lambda: o.lambda, useBias: o.useBias,
    epoch: 0,
  };
}

// r_hat = mu + b_u + b_i + p_u . q_i   (the paper's Equation 4)
function predict(model, u, j) {
  const dot = model.P[u][0] * model.Q[j][0] + model.P[u][1] * model.Q[j][1];
  return model.mu + (model.useBias ? model.bu[u] + model.bi[j] : 0) + dot;
}
function dotOf(model, u, j) {
  return model.P[u][0] * model.Q[j][0] + model.P[u][1] * model.Q[j][1];
}
function rmse(model) {
  const k = knownEntries();
  let s = 0;
  for (const e of k) { const d = e.r - predict(model, e.u, e.j); s += d * d; }
  return Math.sqrt(s / k.length);
}

// One epoch of stochastic gradient descent over the known ratings, in the
// notebook's fixed order. Each update uses the vectors as they were before
// this rating, for both sides.
function trainEpoch(model) {
  for (const e of knownEntries()) {
    const err = e.r - predict(model, e.u, e.j);
    const pu = model.P[e.u].slice(), qi = model.Q[e.j].slice();
    if (model.useBias) {
      model.bu[e.u] += model.lr * (err - model.lambda * model.bu[e.u]);
      model.bi[e.j] += model.lr * (err - model.lambda * model.bi[e.j]);
    }
    for (let f = 0; f < 2; f++) {
      model.P[e.u][f] += model.lr * (err * qi[f] - model.lambda * pu[f]);
      model.Q[e.j][f] += model.lr * (err * pu[f] - model.lambda * qi[f]);
    }
  }
  model.epoch += 1;
  return rmse(model);
}

function trainModel(opts) {
  const o = Object.assign({}, DEFAULTS, opts || {});
  const model = createModel(o);
  const initialRmse = rmse(model);
  const history = [{ epoch: 0, rmse: initialRmse }];
  for (let ep = 1; ep <= o.epochs; ep++) {
    const r = trainEpoch(model);
    if ([1, 2, 5, 10, 25, 50, 100].includes(ep) || ep === o.epochs) history.push({ epoch: ep, rmse: r });
  }
  return { model, initialRmse, finalRmse: rmse(model), history };
}

// SVD++ sketch (the paper's Equation 6, implicit part only): the user's vector
// is enhanced by the normalized sum of implicit item vectors over the movies
// they rated at all, watched-ness regardless of the stars given.
function implicitDemo(model, u, j) {
  const rated = [];
  for (let k = 0; k < MOVIES.length; k++) if (isRated(R[u][k]) && !isHeld(u, k)) rated.push(k);
  const scale = Math.pow(rated.length, -0.5);
  const add = [0, 0];
  for (const k of rated) { add[0] += INIT_X[k][0]; add[1] += INIT_X[k][1]; }
  add[0] *= scale; add[1] *= scale;
  const enhanced = [model.P[u][0] + add[0], model.P[u][1] + add[1]];
  const dot = enhanced[0] * model.Q[j][0] + enhanced[1] * model.Q[j][1];
  const pred = model.mu + (model.useBias ? model.bu[u] + model.bi[j] : 0) + dot;
  return { rated, scale, add, enhanced, pred, basePred: predict(model, u, j) };
}

if (typeof module !== 'undefined' && module.exports) {
  module.exports = { USERS, MOVIES, R, HELD, INIT_P, INIT_Q, INIT_X, DEFAULTS,
    isRated, isHeld, knownEntries, globalMean, createModel, predict, dotOf,
    rmse, trainEpoch, trainModel, implicitDemo };
}
