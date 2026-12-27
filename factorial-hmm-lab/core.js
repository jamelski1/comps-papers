// Factorial HMM Lab core: Ghahramani and Jordan (1997) on a toy with 2 chains
// of 2 states each jointly generating one observed signal over 4 time steps.
// The same toy model and the same numbers as the companion notebook
// (factorial-hmm.ipynb): source A adds 1.0 to the signal when on, source B
// adds 0.8, the observation is y = [0.10, 1.05, 1.75, 0.85], each chain stays
// in its state with probability 0.8, and the default noise level is sigma =
// 0.50. Exact inference enumerates all 256 joint state sequences. The
// structured variational approximation factorizes across chains, keeps each
// chain's Markov structure, and iterates fictitious observation probabilities
// with forward-backward as a subroutine, as in the paper. Plain JavaScript,
// no dependencies. Works in the browser and in Node for testing.

const Y = [0.10, 1.05, 1.75, 0.85];   // the one observed signal, T = 4 steps
const W = [1.0, 0.8];                 // contribution of chain A / B when on (0 when off)
const SIGMA_DEFAULT = 0.50;           // observation noise standard deviation
const PI = [0.5, 0.5];                // prior over each chain's first state [off, on]
const P = [[0.8, 0.2], [0.2, 0.8]];   // transition matrix, same for both chains
const T = Y.length;
const FOCUS_T = 1;                    // time step 2 (0-indexed 1), the ambiguous one

// All 16 state sequences of one binary chain over T steps.
function allSequences() {
  const seqs = [];
  for (let n = 0; n < (1 << T); n++) {
    const s = [];
    for (let t = 0; t < T; t++) s.push((n >> (T - 1 - t)) & 1);
    seqs.push(s);
  }
  return seqs;
}
const SEQS = allSequences();

// Prior probability of one chain's sequence: pi for step 1, transitions after.
function seqPrior(s) {
  let p = PI[s[0]];
  for (let t = 1; t < T; t++) p *= P[s[t - 1]][s[t]];
  return p;
}

// Exact posterior by enumeration over all 16 x 16 = 256 joint sequences.
// Returns the joint sequence posterior, the per-time-step 2x2 grids
// (grid[a][b] = P(A = a, B = b at time t | y)), marginals, the explaining-away
// conditionals at the focus step, and the log evidence.
function exactPosterior(sigma) {
  const post = SEQS.map(() => new Array(SEQS.length).fill(0));
  let evidence = 0;
  const norm = Math.pow(Math.sqrt(2 * Math.PI) * sigma, T);
  for (let i = 0; i < SEQS.length; i++) {
    for (let j = 0; j < SEQS.length; j++) {
      let ss = 0;
      for (let t = 0; t < T; t++) {
        const mu = W[0] * SEQS[i][t] + W[1] * SEQS[j][t];
        ss += (Y[t] - mu) * (Y[t] - mu);
      }
      const lik = Math.exp(-0.5 * ss / (sigma * sigma)) / norm;
      post[i][j] = seqPrior(SEQS[i]) * seqPrior(SEQS[j]) * lik;
      evidence += post[i][j];
    }
  }
  for (let i = 0; i < SEQS.length; i++)
    for (let j = 0; j < SEQS.length; j++) post[i][j] /= evidence;

  const grids = [];
  for (let t = 0; t < T; t++) {
    const g = [[0, 0], [0, 0]];
    for (let i = 0; i < SEQS.length; i++)
      for (let j = 0; j < SEQS.length; j++)
        g[SEQS[i][t]][SEQS[j][t]] += post[i][j];
    grids.push(g);
  }
  const margA = grids.map(g => g[1][0] + g[1][1]); // P(A on at t | y)
  const margB = grids.map(g => g[0][1] + g[1][1]); // P(B on at t | y)
  const g = grids[FOCUS_T];
  return {
    post, grids, margA, margB,
    logEvidence: Math.log(evidence),
    focus: {
      grid: g,
      margA: margA[FOCUS_T],
      margB: margB[FOCUS_T],
      pBGivenAOn: g[1][1] / (g[1][0] + g[1][1]),
      pBGivenAOff: g[0][1] / (g[0][0] + g[0][1]),
      covariance: g[1][1] - margA[FOCUS_T] * margB[FOCUS_T],
    },
  };
}

// Forward-backward for one chain with fictitious observation probabilities
// h[t][k]. Returns gamma[t][k] = Q(chain in state k at time t).
function forwardBackward(h) {
  const alpha = [], beta = [];
  for (let t = 0; t < T; t++) { alpha.push([0, 0]); beta.push([0, 0]); }
  for (let k = 0; k < 2; k++) alpha[0][k] = PI[k] * h[0][k];
  normalizeRow(alpha[0]);
  for (let t = 1; t < T; t++) {
    for (let k = 0; k < 2; k++) {
      alpha[t][k] = (alpha[t - 1][0] * P[0][k] + alpha[t - 1][1] * P[1][k]) * h[t][k];
    }
    normalizeRow(alpha[t]);
  }
  beta[T - 1] = [1, 1];
  for (let t = T - 2; t >= 0; t--) {
    for (let k = 0; k < 2; k++) {
      beta[t][k] = P[k][0] * h[t + 1][0] * beta[t + 1][0] +
                   P[k][1] * h[t + 1][1] * beta[t + 1][1];
    }
    normalizeRow(beta[t]);
  }
  const gamma = [];
  for (let t = 0; t < T; t++) {
    const row = [alpha[t][0] * beta[t][0], alpha[t][1] * beta[t][1]];
    normalizeRow(row);
    gamma.push(row);
  }
  return gamma;
}
function normalizeRow(row) {
  const s = row[0] + row[1];
  if (s > 0) { row[0] /= s; row[1] /= s; }
  return row;
}

// Structured variational approximation, the paper's equations (12a) and (12b)
// for this toy. Q factorizes across chains; each chain keeps its Markov
// structure. Chain m sees the residual y minus the other chain's expected
// contribution, and its fictitious observation probability for the on state is
// exp(w_m * residual / sigma^2 - w_m^2 / (2 sigma^2)); the off state, whose
// contribution column is 0, gets 1. Chains take turns until the occupation
// probabilities stop moving. Also returns KL(Q || exact posterior) in bits,
// computed over all 256 joint sequences, which is the gap between the exact
// log evidence and the variational lower bound.
function structuredVariational(sigma) {
  let q = [0, 1].map(() => Y.map(() => [0.5, 0.5])); // q[m][t] = [P(off), P(on)]
  const h = [null, null];
  let iterations = 0;
  for (let it = 0; it < 500; it++) {
    iterations = it + 1;
    const old = q.map(chain => chain.map(row => row.slice()));
    for (let m = 0; m < 2; m++) {
      h[m] = [];
      for (let t = 0; t < T; t++) {
        const residual = Y[t] - W[1 - m] * q[1 - m][t][1];
        const logOn = W[m] * residual / (sigma * sigma) -
                      W[m] * W[m] / (2 * sigma * sigma);
        h[m].push([1, Math.exp(logOn)]);
      }
      // Rescale each row before forward-backward so numbers stay tame; the
      // unscaled h is kept for the KL computation below.
      const hScaled = h[m].map(row => {
        const mx = Math.max(row[0], row[1]);
        return [row[0] / mx, row[1] / mx];
      });
      q[m] = forwardBackward(hScaled);
    }
    let maxChange = 0;
    for (let m = 0; m < 2; m++)
      for (let t = 0; t < T; t++)
        for (let k = 0; k < 2; k++)
          maxChange = Math.max(maxChange, Math.abs(q[m][t][k] - old[m][t][k]));
    if (maxChange < 1e-12) break;
  }

  const grids = [];
  for (let t = 0; t < T; t++) {
    grids.push([
      [q[0][t][0] * q[1][t][0], q[0][t][0] * q[1][t][1]],
      [q[0][t][1] * q[1][t][0], q[0][t][1] * q[1][t][1]],
    ]);
  }

  // Q over sequences: each chain is an HMM with emissions h[m], and Q is the
  // product across chains. KL(Q || P) against the exact sequence posterior.
  const qSeq = [0, 1].map(m => {
    const v = SEQS.map(s => {
      let p = seqPrior(s);
      for (let t = 0; t < T; t++) p *= h[m][t][s[t]];
      return p;
    });
    const total = v.reduce((a, b) => a + b, 0);
    return v.map(x => x / total);
  });
  const exact = exactPosterior(sigma);
  let klNats = 0;
  for (let i = 0; i < SEQS.length; i++)
    for (let j = 0; j < SEQS.length; j++) {
      const qij = qSeq[0][i] * qSeq[1][j];
      if (qij > 0) klNats += qij * Math.log(qij / exact.post[i][j]);
    }

  return {
    q, grids, iterations,
    margA: q[0].map(row => row[1]),
    margB: q[1].map(row => row[1]),
    klBits: klNats / Math.log(2),
    focus: {
      grid: grids[FOCUS_T],
      margA: q[0][FOCUS_T][1],
      margB: q[1][FOCUS_T][1],
      covariance: 0, // exactly zero by construction: Q factorizes across chains
    },
  };
}

// How the exact cost grows with the number of binary chains M (K = 2):
// joint states 2^M, flat transition entries 2^(2M), exact recursion work
// proportional to T * M * 2^(M+1) at T = 100 for scale.
function complexityRows() {
  return [2, 3, 5, 10, 15, 30].map(M => ({
    M,
    jointStates: Math.pow(2, M),
    flatTransitionEntries: Math.pow(2, 2 * M),
    exactWorkT100: 100 * M * Math.pow(2, M + 1),
    factorialTransitionEntries: M * 4,
  }));
}

if (typeof module !== 'undefined' && module.exports) {
  module.exports = { Y, W, SIGMA_DEFAULT, PI, P, T, FOCUS_T,
    exactPosterior, structuredVariational, forwardBackward, complexityRows };
}
