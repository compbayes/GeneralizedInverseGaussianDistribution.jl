# Sampling

`rand` uses rejection sampling, with the three parameter regimes of

> Hörmann, W. and Leydold, J. (2014). Generating generalized inverse Gaussian random variates.
> *Statistics and Computing*, 24, 547-557. [doi:10.1007/s11222-013-9387-3](https://doi.org/10.1007/s11222-013-9387-3)

Since ``1/X \sim \mathrm{GIG}(-\lambda, \psi, \chi)``, it is enough to sample for ``\lambda \geq 0``. With
``\omega = \sqrt{\chi\psi}``, the method is

1. ratio-of-uniforms with mode shift for ``\lambda > 1`` or ``\omega > 1`` (Algorithm 3 of the paper),
2. ratio-of-uniforms without mode shift for ``0 \leq \lambda \leq 1`` and
   ``\min(1/2, \tfrac{2}{3}\sqrt{1-\lambda}) \leq \omega \leq 1`` (Algorithm 2),
3. rejection from a hat function in three parts for ``0 \leq \lambda < 1`` and smaller ``\omega`` (Algorithm 1).
   The hat function is constant around the mode, then proportional to ``x^{\lambda-1}``, and has an exponential tail.

The boundary cases ``\chi = 0`` and ``\psi = 0`` use the gamma sampler in Distributions.jl.

The expected number of proposals for each draw, the rejection constant, is bounded over all parameter values:
the paper proves the bounds 2, 2.62 and 2.73 for the three methods, and finds that it never exceeds 1.5 in
practice. On the grid in the tests, which has ``\lambda`` from 0 to ``10^6`` and ``\omega`` from ``10^{-100}`` to
``10^5``, it is at most 1.5 here too.

The code is not based on the R package GIGrvg, which is only used for comparison in the tests. The tests also
check the constants of each method against the formulas in Algorithms 1-3 of the paper.

## Implementation

The methods are the same as in the paper, but the constants are computed in a different form that is stable
for extreme parameters. The ratio-of-uniforms methods work with ``y = x/m``, where ``m`` is the mode. With

```math
A = \frac{\sqrt{(\lambda-1)^2 + \omega^2} + \lambda - 1}{2}, \quad
B = \frac{\sqrt{(\lambda-1)^2 + \omega^2} - \lambda + 1}{2},
```

the log density of ``y`` relative to its maximum at ``y = 1`` is

```math
\ell(y) = -A (y - 1 - \log y) - B (1/y - 1 + \log y),
```

which is computed without overflow or cancellation for all ``\lambda`` and ``\omega``. The rectangle for the
mode shift method is bounded by the extremes of ``\delta \exp(\ell(1 + \delta)/2)`` over ``\delta > -1``. They
are at ``\delta = 1/t`` for the largest and smallest root of the cubic equation

```math
2t(1 + t)^2 - (A + B)t - A = 0.
```

## Many draws from the same distribution

`rand(d, n)` computes the constants of the algorithm once. For a loop, `sampler` does the same:

```@example
using GeneralizedInverseGaussianDistribution, Random
s = sampler(GIG(-2.0, 1.5, 0.8))
rng = Xoshiro(1)
sum(rand(rng, s) for _ in 1:10_000) / 10_000
```
