# Comparison with stored values from the R package GIGrvg, see reference/make_reference.R
using GeneralizedInverseGaussianDistribution, DelimitedFiles, StableRNGs, Statistics, Test
using HypothesisTests: ApproximateTwoSampleKSTest, KSampleADTest, pvalue

readreference(file) = readdlm(joinpath(@__DIR__, "reference", file), ',', Float64; comments=true, skipstart=2)

@testset "logpdf" begin
    for (λ, χ, ψ, x, reference) in eachrow(readreference("logpdf.csv"))
        @test logpdf(GIG(λ, χ, ψ), x) ≈ reference rtol = 1e-10 atol = 1e-10
    end
end

draws = readreference("draws.csv")

@testset "Draws, λ = $λ, χ = $χ, ψ = $ψ" for (i, (λ, χ, ψ)) in enumerate(eachrow(readreference("parameters.csv")))
    y = draws[:, i]
    x = rand(StableRNG(i), GIG(λ, χ, ψ), 100_000)
    @test pvalue(ApproximateTwoSampleKSTest(x, y)) > 1e-4
    @test pvalue(KSampleADTest(x[1:10_000], y)) > 1e-4
    # The moments of log(X), which has light tails
    logx, logy = log.(x), log.(y)
    @test abs(mean(logx) - mean(logy)) / sqrt(var(logx) / length(x) + var(logy) / length(y)) < 4.5
    squarex, squarey = abs2.(logx .- mean(logx)), abs2.(logy .- mean(logy))
    @test abs(mean(squarex) - mean(squarey)) / sqrt(var(squarex) / length(x) + var(squarey) / length(y)) < 4.5
end
