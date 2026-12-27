# The distribution

## Density

The generalized inverse Gaussian distribution ``\mathrm{GIG}(\lambda, \chi, \psi)`` has density

```math
f(x) = \frac{(\psi/\chi)^{\lambda/2}}{2 K_\lambda(\sqrt{\chi\psi})} x^{\lambda-1}
       \exp\left\{-\frac{1}{2}\left(\frac{\chi}{x} + \psi x\right)\right\}, \quad x > 0,
```

where ``K_\lambda`` is the modified Bessel function of the second kind. The parameters are
``\lambda \in \mathbb{R}``, ``\chi \geq 0`` and ``\psi \geq 0``. This is also the parametrization of the
R package [GIGrvg](https://cran.r-project.org/package=GIGrvg).

## Scale and concentration

With ``\eta = \sqrt{\chi/\psi}`` and ``\omega = \sqrt{\chi\psi}``,

```math
X = \eta Y, \quad Y \sim \mathrm{GIG}(\lambda, \omega, \omega),
```

so ``\eta`` is a scale parameter. This form is available with keywords:

```@example
using GeneralizedInverseGaussianDistribution
GIG(0.5; η = 2.0, ω = 3.0)
```

## Special cases and properties

| Parameters | Distribution |
|:--|:--|
| ``\chi = 0``, ``\lambda > 0`` | Gamma with shape ``\lambda`` and rate ``\psi/2`` |
| ``\psi = 0``, ``\lambda < 0`` | Inverse gamma with shape ``-\lambda`` and scale ``\chi/2`` |
| ``\lambda = -1/2`` | Inverse Gaussian with mean ``\sqrt{\chi/\psi}`` and shape ``\chi`` |

If ``X \sim \mathrm{GIG}(\lambda, \chi, \psi)`` then ``1/X \sim \mathrm{GIG}(-\lambda, \psi, \chi)``.

With ``R_\lambda(\omega) = K_{\lambda+1}(\omega)/K_\lambda(\omega)``, the moments and the mode are

```math
\mathbb{E}(X) = \eta R_\lambda(\omega), \quad
\mathbb{V}(X) = \eta^2 \left(\frac{K_{\lambda+2}(\omega)}{K_\lambda(\omega)} - R_\lambda(\omega)^2\right), \quad
\mathrm{mode}(X) = \frac{\lambda - 1 + \sqrt{(\lambda-1)^2 + \omega^2}}{\psi}.
```

## Numerics

``K_\lambda(\omega)`` overflows or underflows for large ``|\lambda|`` and for small or large ``\omega``. The
density therefore uses the logarithm of ``e^{\omega} K_\lambda(\omega)``, computed

* from the uniform (Debye) expansion for ``|\lambda| \geq 20``,
* from SpecialFunctions.jl for smaller ``|\lambda|``, except when ``\omega`` is so small or so large that this
  fails, where the limiting forms are used.

The moments use the ratios of Bessel functions, from the recurrence
``R_\lambda = 2\lambda/\omega + 1/R_{\lambda-1}``. All computations are in `Float64`, and the results are rounded
to the type of the parameters.

The `cdf` has no closed form, and is computed by numerical integration.
