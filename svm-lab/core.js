// SVM Lab core: Burges (1998) on a toy 2D dataset.
// The same 8 points, the same intruder, the same rings, and the same SMO
// dual solver as the companion notebook (svm.ipynb), so the numbers match
// exactly. Plain JavaScript, no dependencies. Works in the browser and
// in Node for testing.

// Points 0-3 are class +1, points 4-7 are class -1. The hard-margin
// solution is w = (0.6, 0.2), b = -0.4, margin 2/sqrt(0.4) = 3.162...,
// with support vectors point 0 (2,1) and point 4 (-1,0), alpha 0.2 each.
const POINTS = [[2, 1], [3, 2], [2, 3], [4, 1], [-1, 0], [-2, 1], [-1, -1], [-3, -2]];
const LABELS = [1, 1, 1, 1, -1, -1, -1, -1];
// The intruder for the soft-margin step: labeled +1, sitting at (0,-1),
// on the negative side of the hard-margin line.
const INTRUDER = { point: [0, -1], label: 1 };
// Concentric rings for the kernel step: inner ring +1 at radius 1,
// outer ring -1 at radius 2. No line separates them.
const RINGS = [[1, 0], [-1, 0], [0, 1], [0, -1], [2, 0], [-2, 0], [0, 2], [0, -2]];
const RING_LABELS = [1, 1, 1, 1, -1, -1, -1, -1];

function dot(a, b) { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; }

// Kernel matrices. Linear: plain dot product. Quadratic: (x.z)^2, the
// kernel of Burges Section 4, whose feature map is
// phi(x) = (x1^2, sqrt(2) x1 x2, x2^2).
function linearKernel(x, z) { return dot(x, z); }
function quadraticKernel(x, z) { const d = dot(x, z); return d * d; }
function kernelMatrix(points, kernel) {
  return points.map(x => points.map(z => kernel(x, z)));
}

// SMO: solve the SVM dual by repeatedly optimizing one pair of alphas at
// a time, exactly as in the notebook. Maximizes
//   sum(alpha) - 0.5 * sum_ij alpha_i alpha_j y_i y_j K_ij
// subject to 0 <= alpha_i <= C and sum(alpha_i y_i) = 0.
// Deterministic: pairs are visited in fixed order, no randomness.
function smo(K, y, C, sweeps) {
  sweeps = sweeps || 200;
  const n = y.length;
  const alpha = new Array(n).fill(0);
  let b = 0;
  const errors = () => {
    const f = new Array(n).fill(b);
    for (let i = 0; i < n; i++)
      for (let j = 0; j < n; j++) f[i] += alpha[j] * y[j] * K[j][i];
    return f.map((v, i) => v - y[i]);
  };
  for (let s = 0; s < sweeps; s++) {
    let changed = 0;
    for (let i = 0; i < n; i++) {
      for (let j = 0; j < n; j++) {
        if (i === j) continue;
        const E = errors();
        const Ei = E[i], Ej = E[j], ai = alpha[i], aj = alpha[j];
        let L, H;
        if (y[i] !== y[j]) { L = Math.max(0, aj - ai); H = Math.min(C, C + aj - ai); }
        else { L = Math.max(0, ai + aj - C); H = Math.min(C, ai + aj); }
        if (L >= H - 1e-12) continue;
        const eta = 2 * K[i][j] - K[i][i] - K[j][j];
        if (eta >= -1e-12) continue;
        let ajNew = aj - y[j] * (Ei - Ej) / eta;
        ajNew = Math.min(H, Math.max(L, ajNew));
        if (Math.abs(ajNew - aj) < 1e-10) continue;
        const aiNew = ai + y[i] * y[j] * (aj - ajNew);
        const b1 = b - Ei - y[i] * (aiNew - ai) * K[i][i] - y[j] * (ajNew - aj) * K[i][j];
        const b2 = b - Ej - y[i] * (aiNew - ai) * K[i][j] - y[j] * (ajNew - aj) * K[j][j];
        alpha[i] = aiNew; alpha[j] = ajNew;
        if (aiNew > 0 && aiNew < C) b = b1;
        else if (ajNew > 0 && ajNew < C) b = b2;
        else b = (b1 + b2) / 2;
        changed++;
      }
    }
    if (changed === 0) break;
  }
  return { alpha, b };
}

// Train the linear SVM, optionally with the intruder added (9 points).
// Returns w, b, alphas, margin width, per-point decision values, slack,
// and the support vector indices (alpha > 1e-6).
function trainLinear(C, withIntruder) {
  const points = withIntruder ? POINTS.concat([INTRUDER.point]) : POINTS;
  const labels = withIntruder ? LABELS.concat([INTRUDER.label]) : LABELS;
  const { alpha, b } = smo(kernelMatrix(points, linearKernel), labels, C);
  const w = [0, 0];
  points.forEach((p, i) => { w[0] += alpha[i] * labels[i] * p[0]; w[1] += alpha[i] * labels[i] * p[1]; });
  const f = points.map(p => dot(w, p) + b);
  const slack = f.map((v, i) => Math.max(0, 1 - labels[i] * v));
  const wNorm = Math.sqrt(dot(w, w));
  return {
    points, labels, alpha, b, w, f, slack,
    margin: wNorm === 0 ? Infinity : 2 / wNorm,
    supportVectors: alpha.map((a, i) => a > 1e-6 ? i : -1).filter(i => i >= 0),
    errors: f.filter((v, i) => labels[i] * v <= 0).length,
  };
}

// Train the quadratic-kernel SVM on the rings (hard margin, C huge).
// The decision function is sum_i alpha_i y_i (x_i . x)^2 + b. Because of
// the symmetry the alpha split among the ring points is not unique, but
// the decision function is: f(x) = (5 - 2|x|^2) / 3, so the boundary is
// the circle of radius sqrt(2.5) = 1.581...
function trainRings() {
  const { alpha, b } = smo(kernelMatrix(RINGS, quadraticKernel), RING_LABELS, 1000);
  const decide = x => {
    let s = b;
    RINGS.forEach((p, i) => { s += alpha[i] * RING_LABELS[i] * quadraticKernel(p, x); });
    return s;
  };
  return { alpha, b, decide, f: RINGS.map(decide), boundaryRadius: Math.sqrt(2.5) };
}

if (typeof module !== 'undefined' && module.exports) {
  module.exports = { POINTS, LABELS, INTRUDER, RINGS, RING_LABELS,
    linearKernel, quadraticKernel, kernelMatrix, smo, trainLinear, trainRings, dot };
}
