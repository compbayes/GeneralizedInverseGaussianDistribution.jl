# Live comparison with the R package GIGrvg, on new random parameters and draws in every run. It needs R with
# GIGrvg installed, and is not a part of Pkg.test(). Run with
#   julia --project=test/rcompare -e 'using Pkg; Pkg.instantiate()'
#   julia --project=test/rcompare test/rcompare/runtests.jl
using GeneralizedInverseGaussianDistribution, RCall, Test
using HypothesisTests: ApproximateTwoSampleKSTest, KSampleADTest, pvalue

if !rcopy(R"requireNamespace('GIGrvg', quietly = TRUE)")
    @warn "The R package GIGrvg is not installed, so there is nothing to compare with"
    exit()
end

@testset "GIGrvg" begin
    for λmax in (1, 5, 500), _ in 1:20
        λ, χ, ψ = λmax * (2rand() - 1), 10^(6rand() - 5), 10^(6rand() - 4)
        @testset "λ = $λ, χ = $χ, ψ = $ψ" begin
            d = GIG(λ, χ, ψ)
            x = rand(d, 20_000)
            y = rcopy(R"GIGrvg::rgig(20000, $λ, $χ, $ψ)")
            @test pvalue(ApproximateTwoSampleKSTest(x, y)) > 1e-5
            @test pvalue(KSampleADTest(x[1:5000], y[1:5000])) > 1e-5
            points = x[1:100]
            @test logpdf.(d, points) ≈ rcopy(R"GIGrvg::dgig($points, $λ, $χ, $ψ, log = TRUE)") rtol = 1e-9
        end
    end
end
