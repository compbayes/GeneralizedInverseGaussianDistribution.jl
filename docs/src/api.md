# API

```@docs
GeneralizedInverseGaussian
mean(::GeneralizedInverseGaussian)
var(::GeneralizedInverseGaussian)
std(::GeneralizedInverseGaussian)
mode(::GeneralizedInverseGaussian)
logpdf(::GeneralizedInverseGaussian, ::Real)
pdf(::GeneralizedInverseGaussian, ::Real)
cdf(::GeneralizedInverseGaussian, ::Real)
ccdf(::GeneralizedInverseGaussian, ::Real)
rand
sampler(::GeneralizedInverseGaussian)
```

## Internal functions

```@docs
GeneralizedInverseGaussianDistribution.logbesselkx
GeneralizedInverseGaussianDistribution.besselkratio
GeneralizedInverseGaussianDistribution.besselkratio_increment
```
