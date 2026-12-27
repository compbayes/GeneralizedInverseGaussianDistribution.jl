# Run all test files, or only those named: Pkg.test(test_args = ["bessel", "reference"])
using Test

const TESTFILES = ["bessel", "distribution", "sampler", "reference"]

@testset "GeneralizedInverseGaussianDistribution" begin
    for file in (isempty(ARGS) ? TESTFILES : ARGS)
        @testset "$file" include("$file.jl")
    end
end
