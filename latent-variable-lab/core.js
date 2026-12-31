// Latent Variable Lab core: Blei (2014), "Build, Compute, Critique,
// Repeat: Data Analysis with Latent Variable Models," on the same
// toy and the same numbers as the companion notebook
// (latent-variable-models.ipynb). One hidden binary cluster z in
// {low, high}, prior [0.5, 0.5], one observation x = 1 with
// likelihood p(x = 1 | z) = [0.1, 0.9]. Joint [0.05, 0.45],
// evidence 0.5, log evidence -0.6931, exact posterior [0.1, 0.9].
// The variational distribution q is one number, r = q(high).
// Everything is exact because the latent space has two values.
// Plain JavaScript, no dependencies. Works in the browser and in Node.

const CLUSTERS = ['low', 'high'];
const PRIOR = [0.5, 0.5];        // p(z)
const LIKELIHOOD = [0.1, 0.9];   // p(x = 1 | z), we observed x = 1

// q presets. "prior" ignores the observation. "posterior" is the
// exact answer, where the ELBO touches the log evidence.
// "overconfident" claims more certainty than one observation
// supports. "wrong" leans to the cluster the data argues against.
const PRESETS = {
  prior: 0.5,
  posterior: 0.9,
  overconfident: 0.99,
  wrong: 0.1
};

function joint() {
  return PRIOR.map(function (p, i) { return p * LIKELIHOOD[i]; });
}
function evidence() {
  const j = joint();
  return j[0] + j[1];
}
function logEvidence() { return Math.log(evidence()); }
function posterior() {
  const j = joint(), e = evidence();
  return j.map(function (v) { return v / e; });
}
function qDist(r) { return [1 - r, r]; }

// KL divergence KL(p || q) = sum_z p(z) log(p(z) / q(z)), in nats.
function kl(p, q) {
  let total = 0;
  for (let i = 0; i < p.length; i++) {
    if (p[i] > 0) total += p[i] * Math.log(p[i] / q[i]);
  }
  return total;
}

// The two ELBO terms. fit = E_q[log p(x | z)] rewards q for mass on
// clusters that explain the data. tidiness = KL(q || prior) prices
// straying from the prior. ELBO = fit - tidiness.
function fit(r) {
  const q = qDist(r);
  return q[0] * Math.log(LIKELIHOOD[0]) + q[1] * Math.log(LIKELIHOOD[1]);
}
function tidiness(r) { return kl(qDist(r), PRIOR); }
function elbo(r) { return fit(r) - tidiness(r); }

// The gap: KL(q || posterior). The identity the whole lab rests on:
// log evidence = ELBO + KL(q || posterior), for every q. Since KL
// is never negative, the ELBO lower-bounds the log evidence, and
// maximizing the ELBO is exactly minimizing this gap.
function klGap(r) { return kl(qDist(r), posterior()); }

if (typeof module !== 'undefined' && module.exports) {
  module.exports = { CLUSTERS, PRIOR, LIKELIHOOD, PRESETS, joint,
    evidence, logEvidence, posterior, qDist, kl, fit, tidiness,
    elbo, klGap };
}
