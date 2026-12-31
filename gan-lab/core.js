// GAN Lab core: Goodfellow et al. (2014), "Generative Adversarial
// Nets," on the same toy and the same numbers as the companion
// notebook (generative-adversarial-nets.ipynb). The toy world has four
// discrete outcomes, A, B, C, D. The data distribution is
// p_data = [0.4, 0.3, 0.2, 0.1]. The headline generator is its mirror
// image, p_g = [0.1, 0.2, 0.3, 0.4], so every optimal discriminator
// value is a clean fraction: 0.8, 0.6, 0.4, 0.2. Two more generator
// presets matter: matched (p_g = p_data, the equilibrium) and
// collapsed (all mass on A, mode collapse). Everything is exact
// because the world is discrete and tiny.
// Plain JavaScript, no dependencies. Works in the browser and in Node.

const OUTCOMES = ['A', 'B', 'C', 'D'];
const P_DATA = [0.4, 0.3, 0.2, 0.1];

// Generator presets. "toy" is the mirrored generator the notebook
// computes by hand. "matched" is the global optimum of the game.
// "collapsed" puts every sample on the single most common outcome,
// the paper's Helvetica scenario in miniature.
const PRESETS = {
  toy:       [0.1, 0.2, 0.3, 0.4],
  matched:   [0.4, 0.3, 0.2, 0.1],
  collapsed: [1.0, 0.0, 0.0, 0.0]
};

// Optimal discriminator for a fixed generator, outcome by outcome:
// D*(x) = p_data(x) / (p_data(x) + p_g(x)). This is the posterior
// probability that x came from the data when real and fake are shown
// equally often. Where both distributions give zero (never in this
// toy) D is undefined and we return 1/2 by convention.
function optimalDiscriminator(pg) {
  return P_DATA.map(function (pd, i) {
    const denom = pd + pg[i];
    return denom === 0 ? 0.5 : pd / denom;
  });
}

// The two halves of the value function, per outcome:
// dataTerms[x] = p_data(x) * log D*(x), the reward D collects on real
// samples; genTerms[x] = p_g(x) * log(1 - D*(x)), the reward D
// collects on fakes (equivalently, the term G tries to push down).
// A zero probability contributes zero, the 0 log 0 = 0 convention.
function contributions(pg) {
  const D = optimalDiscriminator(pg);
  const dataTerms = P_DATA.map(function (pd, i) {
    return pd === 0 ? 0 : pd * Math.log(D[i]);
  });
  const genTerms = pg.map(function (p, i) {
    return p === 0 ? 0 : p * Math.log(1 - D[i]);
  });
  return { D: D, dataTerms: dataTerms, genTerms: genTerms };
}

// V(D*, G) = sum_x p_data(x) log D*(x) + p_g(x) log(1 - D*(x)).
// D maximizes V, G minimizes it. At the optimum p_g = p_data this is
// -log 4, about -1.3863, and it can never go lower.
function valueFunction(pg) {
  const c = contributions(pg);
  let v = 0;
  for (let i = 0; i < 4; i++) v += c.dataTerms[i] + c.genTerms[i];
  return v;
}

// KL divergence KL(p || q) = sum_x p(x) log(p(x) / q(x)), in nats.
function kl(p, q) {
  let total = 0;
  for (let i = 0; i < p.length; i++) {
    if (p[i] > 0) total += p[i] * Math.log(p[i] / q[i]);
  }
  return total;
}

// Jensen-Shannon divergence between p_data and p_g:
// JSD = (1/2) KL(p_data || m) + (1/2) KL(p_g || m), where m is the
// average distribution (p_data + p_g) / 2. Symmetric, always finite,
// zero only when the two distributions match, at most log 2.
function jsd(pg) {
  const m = P_DATA.map(function (pd, i) { return (pd + pg[i]) / 2; });
  return 0.5 * kl(P_DATA, m) + 0.5 * kl(pg, m);
}
function midpoint(pg) {
  return P_DATA.map(function (pd, i) { return (pd + pg[i]) / 2; });
}

// The paper's identity, checked in verify.js for every preset:
// V(D*, G) = -log 4 + 2 * JSD(p_data || p_g). So once D is optimal,
// minimizing V over G is exactly minimizing the JSD, whose floor is
// zero at p_g = p_data.
function valueFromJsd(pg) {
  return -Math.log(4) + 2 * jsd(pg);
}

// Generator partway between the mirrored toy and the matched optimum:
// pg(t) = (1 - t) * toy + t * p_data. t = 0 is the notebook toy,
// t = 1 is equilibrium. The lab slider walks this path and V falls
// monotonically toward -log 4.
function mixToMatched(t) {
  return PRESETS.toy.map(function (p, i) {
    return (1 - t) * p + t * P_DATA[i];
  });
}

// Why the original generator objective saturates. If D(G(z)) is the
// discriminator's score on a fake and we differentiate with respect
// to D's logit (the raw score before the sigmoid), then:
//   d/dlogit log(1 - D) = -D        (original objective, minimized)
//   d/dlogit -log D     = -(1 - D)  (modified objective, minimized)
// When D confidently rejects fakes, D near 0, the original gradient
// vanishes while the modified one is near its maximum.
function gradOriginal(d) { return -d; }
function gradModified(d) { return -(1 - d); }

if (typeof module !== 'undefined' && module.exports) {
  module.exports = { OUTCOMES, P_DATA, PRESETS, optimalDiscriminator,
    contributions, valueFunction, kl, jsd, midpoint, valueFromJsd,
    mixToMatched, gradOriginal, gradModified };
}
