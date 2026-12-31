# Kingma branch: learning kit (supplemental)

Paper: Diederik P. Kingma and Max Welling (2013), "Auto-Encoding Variational Bayes," arXiv:1312.6114, ICLR 2014. **Supplemental reading: this is not one of the 30 papers on the comps reading list.** JL requested it Dec 31, 2026, after checking his handwritten contrast of diffusion, GANs, and VAEs. It pairs with Blei (2014), paper 20: the VAE is amortized variational inference, the same ELBO with a network producing q.

Work through the files in this order.

1. `auto-encoding-variational-bayes.ipynb`: the machinery made exact in numpy on a toy small enough to check by hand. One continuous latent dimension, prior N(0, 1), decoder p(x | z) = N(z, 0.5^2). Point A, x = 1.0, encoder mu = 0.8, sigma = 0.6: KL 0.5108, reconstruction -1.0258, ELBO -1.5366. Point B, x = -0.5, mu = -0.4, sigma = 0.8: KL 0.1231, reconstruction -1.5258, ELBO -1.6489. Then the closed-form Gaussian KL term by term, the fit-versus-tidiness trade across prior, overconfident, drifted, and too-fuzzy summaries, the reparameterization trick with a gradient table, generation from the prior, and the GAN and diffusion contrasts. Every step follows the same four beats: this is what we start with, next this is what we have, next this is what we do, next this is what this is. The notebook is already executed, so the outputs are in the file.
2. `vae-lab/`: the same toy and the same numbers as the notebook, as a clickable page. Presets for both encoder summaries, q = prior, overconfident, drifted, and too fuzzy, plus mu and sigma sliders with live reconstruction, KL, and ELBO, and an epsilon slider for the reparameterization gradient table.
3. This file: how the model works in plain words, the numbers a committee can ask for, the limitations, and practice questions with model answers at oral exam length.

The one sentence version of the whole paper: train an encoder network to predict the parameters of an approximate posterior over a continuous latent variable, and a decoder network to rebuild the data from a sample of that latent, by maximizing the ELBO, made differentiable by moving the sampling noise into an auxiliary variable.

## How the model works, in plain words

JL's phrasing carries the whole model: squeeze data into a fuzzy summary, rebuild the data from that summary, and keep the summaries tidy. The encoder does the squeezing, outputting a mean mu and standard deviation sigma for a Gaussian q(z | x). The latent is continuous, not discrete; the discrete codebook cousin is VQ-VAE, the autoencoder inside Stable Diffusion from paper 1. The decoder does the rebuilding, p(x | z). The KL term does the tidying, pricing summaries that drift from the N(0, 1) prior, get overconfident, or get too fuzzy.

The problem the paper solves: a neural decoder makes the posterior p(z | x) intractable and breaks the conjugacy that classical variational inference in LDA (paper 10) and MMSB (paper 18) relies on, and per-data-point variational optimization does not scale anyway. Two ideas remove both obstacles. Amortized inference: the encoder predicts q's parameters from the data point, one forward pass, shared across the dataset, transferring to unseen data. The reparameterization trick: write the sample as z = mu + sigma * epsilon with epsilon standard normal noise drawn outside the network, so z is a deterministic function of the encoder outputs and gradients flow, dz/dmu = 1, dz/dsigma = epsilon. Together they make the ELBO trainable by minibatch gradient descent, encoder and decoder jointly, end to end.

The objective is unchanged from paper 20: ELBO = E_q[log p(x | z)] - KL(q || prior), a lower bound on the log evidence with gap KL(q || posterior). The Gaussian KL is closed form, 0.5 * (mu^2 + sigma^2 - log sigma^2 - 1) per dimension, zero only at the prior. The reconstruction expectation is estimated from reparameterized samples. Generation discards the encoder, samples z from the prior, and decodes; that works only because the KL term kept summaries in prior territory during training.

## The numbers to have ready

Toy numbers from the notebook, if asked to compute live. Point A (x = 1.0, mu = 0.8, sigma = 0.6): KL = 0.5 * (0.64 + 0.36 + 1.0217 - 1) = 0.5108, reconstruction -1.0258, ELBO -1.5366. Point B (x = -0.5, mu = -0.4, sigma = 0.8): KL 0.1231, reconstruction -1.5258, ELBO -1.6489. Special cases at x = 1.0: q = prior, KL 0, ELBO -4.2258; overconfident (mu = 0.8, sigma = 0.1), best reconstruction -0.3258 but KL 2.1276, ELBO -2.4534; drifted (mu = 2.0, sigma = 0.6), KL 2.1908, ELBO -5.1366; too fuzzy (mu = 0.8, sigma = 2.0), KL 1.1269, ELBO -9.4326. Reparameterization gradients at point A: epsilon -1, -0.5, 0, 0.5, 1 gives z 0.2, 0.5, 0.8, 1.1, 1.4 and d loss/d mu -1.6, -1.0, -0.4, 0.2, 0.8, averaging to the analytic -0.4. Paper evidence at headline level: MNIST and Frey Face, latent dimensions in the tens, held-out likelihood bounds ahead of wake-sleep and mean-field baselines, smooth latent traversals. The contribution is the estimator and the amortization, not sample quality.

## Mock oral questions, with model answers

**Q1. What is a VAE, in one breath?**
An encoder network squeezes data into a fuzzy continuous summary, a Gaussian with predicted mean and variance; a decoder rebuilds data from a sample of that summary; training maximizes the ELBO, reconstruction fit minus KL to a standard normal prior, which keeps the summaries tidy. Amortized variational inference with neural networks on both sides.

**Q2. What are the paper's two ideas, and what obstacle does each remove?**
Amortized inference removes per-data-point variational optimization: the encoder predicts q's parameters, so inference is one forward pass and transfers to unseen data. The reparameterization trick removes the gradient block at the sampling step: z = mu + sigma * epsilon makes the sample a deterministic function of the encoder outputs, dz/dmu = 1, dz/dsigma = epsilon, so backpropagation reaches the encoder. Without the first it does not scale; without the second it does not train by gradient descent at all.

**Q3. Derive the tidiness term and its behavior.**
For q = N(mu, sigma^2) against prior N(0, 1), KL = 0.5 * (mu^2 + sigma^2 - log sigma^2 - 1) per dimension, closed form, no sampling. Zero exactly at mu = 0, sigma = 1. Drift charges mu^2, overconfidence charges -log sigma^2 which explodes as sigma shrinks, excess fuzz charges sigma^2. In the toy, point A pays 0.5108 at sigma 0.6 and would pay 2.1276 squeezed to sigma 0.1, which is why summaries stay fuzzy and why prior sampling works at generation time.

**Q4. VAE versus GAN versus diffusion.**
The GAN (paper 19) generates in one step, trained adversarially, no encoder and no explicit likelihood: sharp samples, mode collapse, unstable training. Diffusion (paper 1) trains a variational bound over a long denoising chain: iterative generation, best sample quality, slow sampling. The VAE is the one-step, single-latent member of the variational family: stable bound training, a usable latent space and encoder, softer averaged samples because the likelihood-optimal prediction under uncertainty is the mean of plausible outputs.

**Q5. Why must the latent be continuous?**
The reparameterization trick needs dz/dsigma to exist. A discrete sample has no such derivative, so discrete latents need score-function estimators with high variance or continuous relaxations. VQ-VAE, the discrete codebook autoencoder inside Stable Diffusion, trains its codebook with a straight-through estimator and commitment losses instead. The standard VAE latent is a continuous Gaussian, and that continuity is load-bearing, not incidental.

**Q6. Limitations, including posterior collapse.**
Samples are blurry because reconstruction likelihood averages over plausible outputs. The ELBO is a bound, not the likelihood, and its gap includes the Gaussian family restriction plus the amortization gap from sharing one encoder. Posterior collapse: with a powerful decoder, especially autoregressive, the KL term can drive q to the prior for every input, the latent carries no information, and generation ignores z; KL annealing and free bits are the standard countermeasures. Latent dimensions are identifiable only up to rotation and permutation without extra assumptions, so reading meaning into single dimensions needs care.
