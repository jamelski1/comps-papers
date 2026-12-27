// Deep Learning Lab core: LeCun, Bengio and Hinton (2015) in miniature.
// The same toy network, the same starting weights, and the same image grid as
// the companion notebook (deep-learning.ipynb), so every number matches: a
// 2-input, 3-hidden-unit, 1-output network learning XOR, trained by full batch
// gradient descent at learning rate 0.5, plus one convolution filter over a
// 6 by 6 grid with ReLU and 2 by 2 max pooling. Gradients are derived by hand
// (the chain rule), no autograd. Plain JavaScript, no dependencies. Works in
// the browser and in Node for testing.

// XOR: the output is 1 exactly when the two inputs differ. No straight line
// separates the 1s from the 0s in the input space, which is the whole point:
// the hidden layer has to learn a representation where a line does work.
const X = [[0, 0], [0, 1], [1, 0], [1, 1]];
const Y = [0, 1, 1, 0];

// Fixed starting weights, identical to the notebook. They are small and, just
// as important, different from each other: if two hidden units started with
// identical weights they would receive identical gradients and stay identical
// forever, and the network would really have one hidden unit.
const W1_INIT = [[0.8, -0.5, 0.3], [-0.4, 0.9, -0.7]]; // W1[i][j]: input i to hidden j
const B1_INIT = [0.1, -0.2, 0.05];
const W2_INIT = [0.7, -0.6, 0.5];                     // W2[j]: hidden j to output
const B2_INIT = -0.1;
const LEARNING_RATE = 0.5;
const TRAIN_EPOCHS = 2000;

function initialState() {
  return {
    W1: W1_INIT.map(row => row.slice()),
    b1: B1_INIT.slice(),
    W2: W2_INIT.slice(),
    b2: B2_INIT,
    epoch: 0,
  };
}

function sigmoid(z) { return 1 / (1 + Math.exp(-z)); }

// Forward pass for one input [x1, x2]. Returns the hidden pre-activations z1,
// the hidden activations h (the learned representation), the output
// pre-activation z2, and the prediction p, a probability that the answer is 1.
function forward(state, x) {
  const z1 = [0, 1, 2].map(j => x[0] * state.W1[0][j] + x[1] * state.W1[1][j] + state.b1[j]);
  const h = z1.map(v => Math.tanh(v));
  const z2 = h[0] * state.W2[0] + h[1] * state.W2[1] + h[2] * state.W2[2] + state.b2;
  return { z1, h, z2, p: sigmoid(z2) };
}

function predictions(state) { return X.map(x => forward(state, x).p); }

// Binary cross entropy, averaged over the 4 examples. It punishes confident
// wrong answers heavily: predicting 0.99 when the target is 0 costs far more
// than predicting 0.6.
function loss(state) {
  let total = 0;
  for (let n = 0; n < X.length; n++) {
    const p = forward(state, X[n]).p;
    total += -(Y[n] * Math.log(p) + (1 - Y[n]) * Math.log(1 - p));
  }
  return total / X.length;
}

// Backpropagation, by hand. For binary cross entropy with a sigmoid output,
// the error derivative at the output simplifies to dz2 = (p - y) / N. Each
// output weight's gradient is the hidden activation below it times dz2. The
// error then flows back through W2 to the hidden units, where multiplying by
// (1 - h^2), the derivative of tanh, converts it to dz1, and each input
// weight's gradient is the input below it times dz1. Gradients accumulate
// (sum) over the 4 examples; dz2 already carries the 1/N.
function gradients(state) {
  const gW1 = [[0, 0, 0], [0, 0, 0]];
  const gb1 = [0, 0, 0];
  const gW2 = [0, 0, 0];
  let gb2 = 0;
  for (let n = 0; n < X.length; n++) {
    const { h, p } = forward(state, X[n]);
    const dz2 = (p - Y[n]) / X.length;
    for (let j = 0; j < 3; j++) gW2[j] += h[j] * dz2;
    gb2 += dz2;
    for (let j = 0; j < 3; j++) {
      const dz1 = dz2 * state.W2[j] * (1 - h[j] * h[j]);
      gW1[0][j] += X[n][0] * dz1;
      gW1[1][j] += X[n][1] * dz1;
      gb1[j] += dz1;
    }
  }
  return { gW1, gb1, gW2, gb2 };
}

// One epoch of full batch gradient descent: compute the gradient on all 4
// examples, then move every parameter a learning-rate-sized step against it.
// The paper's stochastic gradient descent does the same on small batches.
function trainEpoch(state, lr) {
  const g = gradients(state);
  for (let i = 0; i < 2; i++) for (let j = 0; j < 3; j++) state.W1[i][j] -= lr * g.gW1[i][j];
  for (let j = 0; j < 3; j++) { state.b1[j] -= lr * g.gb1[j]; state.W2[j] -= lr * g.gW2[j]; }
  state.b2 -= lr * g.gb2;
  state.epoch += 1;
  return state;
}

function trainEpochs(state, n, lr) {
  for (let e = 0; e < n; e++) trainEpoch(state, lr);
  return state;
}

// ---- Convolution demo: the same grid and filter as the notebook ----
// A 6 by 6 image with a bright block in the top right. The filter is a
// vertical edge detector: -1 down the left column, 0 in the middle, +1 down
// the right, so it answers strongly where brightness jumps from dark on the
// left to bright on the right, and stays silent on flat regions.
const IMAGE = [
  [0, 0, 0, 1, 1, 1],
  [0, 0, 0, 1, 1, 1],
  [0, 0, 0, 1, 1, 1],
  [0, 0, 0, 0, 0, 0],
  [0, 0, 0, 0, 0, 0],
  [0, 0, 0, 0, 0, 0],
];
const FILTER = [[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]];

// Slide the 3 by 3 filter over every position it fits (4 by 4 positions on a
// 6 by 6 image). At each position, multiply the patch by the filter element
// by element and sum. The same 9 weights are reused at every position: that
// is shared weights, one of the paper's four ConvNet ideas.
function convolve(image, filter) {
  const out = [];
  for (let r = 0; r + filter.length <= image.length; r++) {
    const row = [];
    for (let c = 0; c + filter[0].length <= image[0].length; c++) {
      let s = 0;
      for (let i = 0; i < filter.length; i++)
        for (let j = 0; j < filter[0].length; j++) s += image[r + i][c + j] * filter[i][j];
      row.push(s);
    }
    out.push(row);
  }
  return out;
}

function reluGrid(grid) { return grid.map(row => row.map(v => Math.max(0, v))); }

// 2 by 2 max pooling with stride 2: each disjoint 2 by 2 block of the feature
// map collapses to its maximum. The map shrinks, and the exact position of a
// feature inside its block stops mattering, which is invariance to small
// shifts.
function maxPool2(grid) {
  const out = [];
  for (let r = 0; r + 1 < grid.length; r += 2) {
    const row = [];
    for (let c = 0; c + 1 < grid[0].length; c += 2)
      row.push(Math.max(grid[r][c], grid[r][c + 1], grid[r + 1][c], grid[r + 1][c + 1]));
    out.push(row);
  }
  return out;
}

if (typeof module !== 'undefined' && module.exports) {
  module.exports = { X, Y, W1_INIT, B1_INIT, W2_INIT, B2_INIT, LEARNING_RATE, TRAIN_EPOCHS,
    IMAGE, FILTER, initialState, sigmoid, forward, predictions, loss, gradients,
    trainEpoch, trainEpochs, convolve, reluGrid, maxPool2 };
}
