// VAE Lab core: Kingma and Welling (2013), "Auto-Encoding
// Variational Bayes," supplemental reading (not one of the 30
// comps papers), on the same toy and the same numbers as the
// companion notebook (auto-encoding-variational-bayes.ipynb).
// One-dimensional continuous latent z, prior N(0, 1), decoder
// p(x | z) = N(z, 0.5^2). The encoder outputs (mu, sigma) for
// each data point, defining q(z | x) = N(mu, sigma^2): squeeze
// data into a fuzzy summary, rebuild the data from that summary,
// keep the summaries tidy. Everything is exact: the KL to the
// prior has a closed form and the reconstruction expectation
// splits into (x - mu)^2 + sigma^2.
// Plain JavaScript, no dependencies. Works in the browser and in Node.

const DECODER_SD = 0.5;

// The two data points and their encoder outputs.
const POINTS = {
  A: { x: 1.0, mu: 0.8, sigma: 0.6 },
  B: { x: -0.5, mu: -0.4, sigma: 0.8 }
};

// Summary presets, all scored against point A's x = 1.0 except
// "B", which is point B's own encoder summary at x = -0.5.
// "prior" ignores the data. "overconfident" squeezes sigma and
// pays for certainty in KL. "drifted" wanders from the prior.
// "fuzzy" keeps the center and inflates sigma.
const PRESETS = {
  A: { x: 1.0, mu: 0.8, sigma: 0.6 },
  B: { x: -0.5, mu: -0.4, sigma: 0.8 },
  prior: { x: 1.0, mu: 0.0, sigma: 1.0 },
  overconfident: { x: 1.0, mu: 0.8, sigma: 0.1 },
  drifted: { x: 1.0, mu: 2.0, sigma: 0.6 },
  fuzzy: { x: 1.0, mu: 0.8, sigma: 2.0 }
};

// Tidiness: KL(N(mu, sigma^2) || N(0, 1)) in closed form, nats.
// Zero exactly at mu = 0, sigma = 1; grows with drift (mu^2),
// overconfidence (-log sigma^2), and excess fuzz (sigma^2).
function klToPrior(mu, sigma) {
  return 0.5 * (mu * mu + sigma * sigma - Math.log(sigma * sigma) - 1);
}

// Fit: E_q[log p(x | z)] for p(x | z) = N(z, DECODER_SD^2).
// Expected squared error splits into center error plus fuzz.
function reconTerm(x, mu, sigma) {
  const c = -0.5 * Math.log(2 * Math.PI * DECODER_SD * DECODER_SD);
  const expectedSqErr = (x - mu) * (x - mu) + sigma * sigma;
  return c - expectedSqErr / (2 * DECODER_SD * DECODER_SD);
}

function elbo(x, mu, sigma) {
  return reconTerm(x, mu, sigma) - klToPrior(mu, sigma);
}

// The reparameterization trick: z = mu + sigma * epsilon, with
// epsilon ~ N(0, 1) drawn outside the network. dz/dmu = 1 and
// dz/dsigma = epsilon, so gradients reach the encoder.
function sampleZ(mu, sigma, epsilon) { return mu + sigma * epsilon; }
function sqLoss(x, z) { return (x - z) * (x - z); }
function dLossDMu(x, mu, sigma, epsilon) {
  return -2 * (x - sampleZ(mu, sigma, epsilon));
}
function dLossDSigma(x, mu, sigma, epsilon) {
  return -2 * (x - sampleZ(mu, sigma, epsilon)) * epsilon;
}

if (typeof module !== 'undefined' && module.exports) {
  module.exports = { DECODER_SD, POINTS, PRESETS, klToPrior,
    reconTerm, elbo, sampleZ, sqLoss, dLossDMu, dLossDSigma };
}
