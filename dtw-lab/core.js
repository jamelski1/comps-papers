// DTW Lab core: Rakthanmanon et al. (2012), the UCR Suite, on the same
// toys and the same numbers as the companion notebook
// (dtw-subsequence-search.ipynb). Squared distances throughout, as in the
// paper. The long series T is written out literally, with a spike pattern
// planted at position 12 scaled by 3 and offset by 20; the query is
// Q = [0, 1, 3, 5, 3, 1, 0, 1], z-normalized, window R = 1 by default.
// Plain JavaScript, no dependencies. Works in the browser and in Node.

const T = [-0.84, 0.45, 1.14, -1.68, -0.96, -1.89, -2.76, 0.04, -0.86, -1.16,
  -1.52, -0.34, 20.10, 22.80, 29.15, 35.00, 28.90, 23.20, 20.05, 22.85,
  -5.25, -5.45, -5.30, -5.88, -5.67, -5.64, -6.23, -6.95, -7.22, -7.90,
  -9.48, -7.90, -8.47, -9.84, -8.66, -8.95, -8.93, -8.33, -9.78, -8.27,
  -10.42, -8.69, -9.72, -9.37, -7.75, -8.99, -10.58, -10.95, -9.33, -9.59,
  -8.33, -8.37, -10.31, -10.34, -8.56, -8.32, -8.59, -7.96, -7.82, -8.75,
  -7.55, -8.47, -8.93, -7.92, -8.73, -8.47, -9.05, -8.09, -9.16, -9.55,
  -8.29, -10.27, -9.64, -9.71, -7.61, -9.93, -8.30, -9.30, -9.39, -9.63,
  -9.09, -8.31, -8.76, -8.70, -9.12, -8.63, -9.58, -11.59, -9.68, -10.31,
  -11.35, -8.77, -7.49, -7.88, -8.86, -8.33, -7.45, -8.02, -9.12, -10.42,
  -10.53, -10.45, -10.56, -9.48, -10.99, -10.12, -10.95, -9.23, -11.23, -10.45,
  -9.92, -10.66, -8.85, -9.10, -10.62, -10.27, -10.42, -13.33, -10.46, -10.59,
  -10.42, -11.71, -11.13, -12.26, -11.84, -12.31, -13.86, -12.12, -14.84, -14.25,
  -15.90, -12.72, -13.13, -14.09, -13.54, -13.12, -13.07, -13.61, -13.67, -14.05,
  -12.22, -13.31, -13.84, -14.73, -15.15, -14.12, -14.25, -14.69, -14.44, -15.04,
  -14.63, -14.07, -15.42, -15.28, -15.50, -15.42, -17.61, -17.01, -16.51, -15.52];
const Q_RAW = [0, 1, 3, 5, 3, 1, 0, 1];
const R_DEFAULT = 1;
const PLANTED = 12;

// Step 1 toy: same peak, one step out of phase.
const Q_PEAK = [0, 0, 4, 0, 0, 0];
const C_PEAK = [0, 0, 0, 4, 0, 0];

// Step 2 toy: DTW by hand, unequal lengths.
const Q_HAND = [1, 3, 2, 5, 3];
const C_HAND = [1, 2, 4, 3, 5, 3];

// Step 5 toy: LB_Keogh envelope.
const Q_ENV = [0, 1, 3, 1, 0, 1];
const C_GOOD = [0, 2, 3, 1, 0, 1];
const C_BAD = [0, 1, 0, 1, 4, 1];

function znorm(x) {
  const mean = x.reduce((a, b) => a + b, 0) / x.length;
  const variance = x.reduce((a, b) => a + (b - mean) * (b - mean), 0) / x.length;
  const std = Math.sqrt(variance);
  return x.map(v => (v - mean) / std);
}

const Q = znorm(Q_RAW);
const N = Q.length;

function euclidean2(q, c) {
  let s = 0;
  for (let i = 0; i < q.length; i++) s += (q[i] - c[i]) * (q[i] - c[i]);
  return s;
}

// Cumulative DTW cost matrix with Sakoe-Chiba window R (null = no window).
// Returns { D, dist, path, cells } with path as [i, j] pairs, 0-based.
function dtwMatrix(q, c, R) {
  const n = q.length, m = c.length;
  const D = Array.from({ length: n }, () => new Array(m).fill(Infinity));
  let cells = 0;
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < m; j++) {
      if (R !== null && R !== undefined && Math.abs(i - j) > R) continue;
      cells++;
      const cost = (q[i] - c[j]) * (q[i] - c[j]);
      if (i === 0 && j === 0) { D[i][j] = cost; continue; }
      const up = i > 0 ? D[i - 1][j] : Infinity;
      const left = j > 0 ? D[i][j - 1] : Infinity;
      const diag = (i > 0 && j > 0) ? D[i - 1][j - 1] : Infinity;
      D[i][j] = cost + Math.min(up, left, diag);
    }
  }
  let i = n - 1, j = m - 1;
  const path = [[i, j]];
  while (i !== 0 || j !== 0) {
    const options = [];
    if (i > 0 && j > 0) options.push([D[i - 1][j - 1], i - 1, j - 1]);
    if (i > 0) options.push([D[i - 1][j], i - 1, j]);
    if (j > 0) options.push([D[i][j - 1], i, j - 1]);
    options.sort((a, b) => a[0] - b[0]);
    i = options[0][1]; j = options[0][2];
    path.push([i, j]);
  }
  path.reverse();
  return { D, dist: D[n - 1][m - 1], path, cells };
}

function dtw2(q, c, R) { return dtwMatrix(q, c, R).dist; }

// LB_Keogh envelope around a series with window R.
function envelope(x, R) {
  const U = [], L = [];
  for (let i = 0; i < x.length; i++) {
    let hi = -Infinity, lo = Infinity;
    for (let j = Math.max(0, i - R); j <= Math.min(x.length - 1, i + R); j++) {
      if (x[j] > hi) hi = x[j];
      if (x[j] < lo) lo = x[j];
    }
    U.push(hi); L.push(lo);
  }
  return { U, L };
}

// Per-position LB_Keogh penalties: candidate poking out of query envelope.
function lbPenaltiesEQ(c, U, L) {
  return c.map((v, i) => v > U[i] ? (v - U[i]) * (v - U[i])
                       : v < L[i] ? (v - L[i]) * (v - L[i]) : 0);
}

// Reversed bound: envelope around candidate, query pokes out.
function lbKeoghEC(c, R) {
  const { U, L } = envelope(c, R);
  return lbPenaltiesEQ(Q, U, L).reduce((a, b) => a + b, 0);
}

function lbKimFL(q, c) {
  const a = q[0] - c[0], b = q[q.length - 1] - c[c.length - 1];
  return a * a + b * b;
}

// Row-by-row DTW with early abandoning against best-so-far, using the
// not-yet-counted LB_Keogh penalties as the remaining lower bound.
function dtwEarlyAbandon(c, pen, best, R) {
  const D = Array.from({ length: N }, () => new Array(N).fill(Infinity));
  const suffix = new Array(N + 1).fill(0);
  for (let k = N - 1; k >= 0; k--) suffix[k] = suffix[k + 1] + pen[k];
  let cells = 0;
  for (let i = 0; i < N; i++) {
    for (let j = Math.max(0, i - R); j <= Math.min(N - 1, i + R); j++) {
      cells++;
      const cost = (Q[i] - c[j]) * (Q[i] - c[j]);
      if (i === 0 && j === 0) { D[i][j] = cost; continue; }
      const up = i > 0 ? D[i - 1][j] : Infinity;
      const left = j > 0 ? D[i][j - 1] : Infinity;
      const diag = (i > 0 && j > 0) ? D[i - 1][j - 1] : Infinity;
      D[i][j] = cost + Math.min(up, left, diag);
    }
    if (i < N - 1) {
      const rowMin = Math.min(...D[i]);
      const bound = rowMin + suffix[Math.min(N, i + R + 1)];
      if (bound >= best) return { dist: Infinity, cells, finished: false };
    }
  }
  return { dist: D[N - 1][N - 1], cells, finished: true };
}

function candidates() {
  const out = [];
  for (let i = 0; i + N <= T.length; i++) out.push(znorm(T.slice(i, i + N)));
  return out;
}

function bandCells(R) {
  let cells = 0;
  for (let i = 0; i < N; i++)
    for (let j = 0; j < N; j++) if (Math.abs(i - j) <= R) cells++;
  return cells;
}

// Brute force: DTW on every candidate, no pruning.
function bruteForce(R) {
  const cands = candidates();
  let best = Infinity, bestPos = -1;
  cands.forEach((c, i) => {
    const d = dtw2(Q, c, R);
    if (d < best) { best = d; bestPos = i; }
  });
  return { best, bestPos, count: cands.length, cells: cands.length * bandCells(R) };
}

// The UCR Suite cascade, left to right, counting survivors per stage.
function cascade(R) {
  const cands = candidates();
  const { U, L } = envelope(Q, R);
  let best = Infinity, bestPos = -1, cellsUsed = 0;
  const survivors = { kim: 0, keoghEQ: 0, keoghEC: 0, dtwStarted: 0, dtwFinished: 0 };
  const trace = [];
  cands.forEach((c, i) => {
    if (lbKimFL(Q, c) >= best) return;
    survivors.kim++;
    const pen = lbPenaltiesEQ(c, U, L);
    let s = 0, ok = true;
    for (const p of pen) {           // early abandoning inside the bound
      s += p;
      if (s >= best) { ok = false; break; }
    }
    if (!ok) return;
    survivors.keoghEQ++;
    if (lbKeoghEC(c, R) >= best) return;
    survivors.keoghEC++;
    survivors.dtwStarted++;
    const r = dtwEarlyAbandon(c, pen, best, R);
    cellsUsed += r.cells;
    trace.push({ pos: i, finished: r.finished, dist: r.finished ? r.dist : null, cells: r.cells });
    if (r.finished) {
      survivors.dtwFinished++;
      if (r.dist < best) { best = r.dist; bestPos = i; }
    }
  });
  return { best, bestPos, count: cands.length, survivors, cellsUsed, trace };
}

if (typeof module !== 'undefined' && module.exports) {
  module.exports = { T, Q_RAW, Q, N, R_DEFAULT, PLANTED,
    Q_PEAK, C_PEAK, Q_HAND, C_HAND, Q_ENV, C_GOOD, C_BAD,
    znorm, euclidean2, dtwMatrix, dtw2, envelope, lbPenaltiesEQ,
    lbKeoghEC, lbKimFL, dtwEarlyAbandon, candidates, bandCells,
    bruteForce, cascade };
}
