module GeneralizedInverseGaussianDistribution

using Distributions, Random
using QuadGK: quadgk
using SpecialFunctions: besselkx, loggamma

import Distributions: params, partype, mean, var, std, mode, pdf, logpdf, cdf, ccdf, sampler
import Distributions: @check_args, @distr_support
import Random: rand

include("bessel.jl")
include("GeneralizedInverseGaussian.jl")
include("sampler.jl")

export GeneralizedInverseGaussian, GIG
export params, partype, mean, var, std, mode, pdf, logpdf, cdf, ccdf, rand, sampler

end # module
