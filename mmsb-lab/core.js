// MMSB Lab core: Airoldi, Blei, Fienberg and Xing (2008), "Mixed
// Membership Stochastic Blockmodels," on the same toy and the same
// numbers as the companion notebook (mixed-membership-blockmodels.ipynb).
// Six people, K = 2 latent groups, one 2x2 block matrix B, membership
// vectors pi, a bridge node Eve at 50/50, and Fay at 80/20. The marginal
// probability of a directed edge p -> q is the double sum over group
// pairs, pi_p[g] * pi_q[h] * B[g][h], which is pi_p^T B pi_q.
// Plain JavaScript, no dependencies. Works in the browser and in Node.

const NAMES = ['Alice', 'Ben', 'Carol', 'Dan', 'Eve', 'Fay'];
const GROUPS = ['Group 1', 'Group 2'];

// B[g][h] = probability of a directed edge from a sender acting in
// group g to a receiver acting in group h. Deliberately asymmetric:
// group 1 reaches toward group 2 (0.20) far more than group 2 reaches
// back (0.05), so direction matters and p -> q need not equal q -> p.
const B = [[0.80, 0.20],
           [0.05, 0.60]];

// Membership vectors. Alice and Ben are pure group 1, Carol and Dan pure
// group 2, Eve is the 50/50 bridge, Fay leans group 1 at 80/20. Pure
// one-hot vectors are the ordinary stochastic blockmodel special case.
const PI = [[1.0, 0.0],
            [1.0, 0.0],
            [0.0, 1.0],
            [0.0, 1.0],
            [0.5, 0.5],
            [0.8, 0.2]];

// One observed directed adjacency matrix for the toy (12 edges, no
// self-edges). Used only to compare log-likelihoods of the mixed toy
// against hard assignments of Eve and Fay, with B held fixed.
const Y = [[0, 1, 0, 0, 1, 1],
           [1, 0, 0, 0, 0, 1],
           [0, 0, 0, 1, 1, 0],
           [0, 0, 1, 0, 0, 0],
           [1, 0, 1, 0, 0, 0],
           [1, 0, 0, 0, 1, 0]];

// The four terms of the double sum for edge p -> q, as a 2x2 table:
// terms[g][h] = pi_p[g] * pi_q[h] * B[g][h]. Their sum is the marginal
// edge probability. piOverride optionally replaces the membership
// matrix (the lab's Eve slider and hard-assignment toggle use it).
function edgeTerms(p, q, piOverride) {
  const pi = piOverride || PI;
  const terms = [[0, 0], [0, 0]];
  for (let g = 0; g < 2; g++) {
    for (let h = 0; h < 2; h++) {
      terms[g][h] = pi[p][g] * pi[q][h] * B[g][h];
    }
  }
  return terms;
}
function edgeProb(p, q, piOverride) {
  const t = edgeTerms(p, q, piOverride);
  return t[0][0] + t[0][1] + t[1][0] + t[1][1];
}
function probMatrix(piOverride) {
  return NAMES.map((_, p) => NAMES.map((_, q) => edgeProb(p, q, piOverride)));
}

// Posterior over the pair of per-interaction role indicators, given the
// observed edge value y (1 present, 0 absent) and treating pi and B as
// known: proportional to pi_p[g] * pi_q[h] * B[g][h] if y = 1, and to
// pi_p[g] * pi_q[h] * (1 - B[g][h]) if y = 0. This is the exact
// one-pair calculation that the paper's variational phi parameters
// approximate jointly across all pairs.
function posteriorRoles(p, q, y, piOverride) {
  const pi = piOverride || PI;
  const w = [[0, 0], [0, 0]];
  let total = 0;
  for (let g = 0; g < 2; g++) {
    for (let h = 0; h < 2; h++) {
      const like = y === 1 ? B[g][h] : 1 - B[g][h];
      w[g][h] = pi[p][g] * pi[q][h] * like;
      total += w[g][h];
    }
  }
  return { weights: w, total: total,
           posterior: w.map(row => row.map(v => v / total)) };
}

// Membership matrix with Eve (index 4) replaced by [s, 1 - s]. s = 0.5
// is the notebook toy; s = 1 or 0 forces her into one group, the hard
// stochastic blockmodel assignment.
function withEveShare(s) {
  return PI.map((row, i) => i === 4 ? [s, 1 - s] : row.slice());
}
// Membership matrix with Eve and Fay both forced into group 1, or Eve
// into group 2 and Fay into group 1: the two hard rivals in the
// notebook's log-likelihood comparison.
function hardMembership(eveGroup) {
  return PI.map((row, i) => {
    if (i === 4) return eveGroup === 0 ? [1, 0] : [0, 1];
    if (i === 5) return [1, 0];
    return row.slice();
  });
}

// Log-likelihood of the observed Y under a membership matrix, B fixed,
// summing over the 30 directed off-diagonal pairs.
function logLikelihood(piOverride) {
  const P = probMatrix(piOverride);
  let ll = 0;
  for (let p = 0; p < 6; p++) {
    for (let q = 0; q < 6; q++) {
      if (p === q) continue;
      ll += Y[p][q] === 1 ? Math.log(P[p][q]) : Math.log(1 - P[p][q]);
    }
  }
  return ll;
}
function expectedEdges(piOverride) {
  const P = probMatrix(piOverride);
  let total = 0;
  for (let p = 0; p < 6; p++) {
    for (let q = 0; q < 6; q++) {
      if (p !== q) total += P[p][q];
    }
  }
  return total;
}

if (typeof module !== 'undefined' && module.exports) {
  module.exports = { NAMES, GROUPS, B, PI, Y, edgeTerms, edgeProb,
    probMatrix, posteriorRoles, withEveShare, hardMembership,
    logLikelihood, expectedEdges };
}
