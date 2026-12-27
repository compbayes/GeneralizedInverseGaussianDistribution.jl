# GeneralizedInverseGaussianDistribution.jl

[![Docs](https://img.shields.io/badge/docs-dev-blue.svg)](https://compbayes.github.io/GeneralizedInverseGaussianDistribution.jl/dev/)
[![Build Status](https://github.com/compbayes/GeneralizedInverseGaussianDistribution.jl/actions/workflows/CI.yml/badge.svg?branch=main)](https://github.com/compbayes/GeneralizedInverseGaussianDistribution.jl/actions/workflows/CI.yml?query=branch%3Amain)
[![Coverage](https://codecov.io/gh/compbayes/GeneralizedInverseGaussianDistribution.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/compbayes/GeneralizedInverseGaussianDistribution.jl)

## Description

The generalized inverse Gaussian (GIG) distribution for Julia, following the interface of
[Distributions.jl](https://github.com/JuliaStats/Distributions.jl). The density is

```math
f(x) = \frac{(\psi/\chi)^{\lambda/2}}{2 K_\lambda(\sqrt{\chi\psi})} \, x^{\lambda-1} \exp\left(-\frac{1}{2}\left(\frac{\chi}{x} + \psi x\right)\right), \qquad x > 0
```

The density, the moments and the random number generator are accurate for all parameter values, including
`λ` in the hundreds and `χψ` close to zero, where the Bessel function `K_λ` itself overflows. Sampling uses the
rejection methods in the parameter regimes of
[Hörmann and Leydold (2014)](https://doi.org/10.1007/s11222-013-9387-3), with a bounded rejection constant. The
boundary cases `χ = 0` (gamma) and `ψ = 0` (inverse gamma) are included.

## Installation

The package is in the [CompBayesRegistry](https://github.com/compbayes/CompBayesRegistry), which must first be
added to your Julia. Type `]` in the Julia REPL, followed by
```
registry add https://github.com/compbayes/CompBayesRegistry.git
add GeneralizedInverseGaussianDistribution
```

## Example

```julia
using GeneralizedInverseGaussianDistribution
d = GIG(-2.0, 1.5, 0.8)      # short for GeneralizedInverseGaussian(λ, χ, ψ)
mean(d), var(d), mode(d)
rand(d, 10)                  # 10 random draws
logpdf(d, 1.2)
cdf(d, 1.2)                  # by numerical integration
```

## Tests

The tests compare with stored values from the R package GIGrvg. The script `test/reference/make_reference.R` makes
these files, and `test/rcompare/runtests.jl` runs a live comparison when R and GIGrvg are installed.

## How the package was written

The code, tests and documentation were written by [Claude](https://claude.com/claude-code) (Anthropic), based on a
plan made together with Mattias Villani, who also reviewed the code.
