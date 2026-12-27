using GeneralizedInverseGaussianDistribution, Distributions, Test
using QuadGK: quadgk

@testset "Constructors" begin
    d = GIG(-2.0, 1.5, 0.8)
    @test GIG === GeneralizedInverseGaussian
    @test params(d) === (-2.0, 1.5, 0.8)
    @test params(GIG(-2, 1.5, 0.8f0)) == (-2.0, 1.5, Float64(0.8f0))
    @test params(GIG(1, 2, 3)) === (1.0, 2.0, 3.0)
    @test GIG(1, 2, 3) == GIG(1.0, 2.0, 3.0)
    @test partype(GIG(1.0f0, 2.0f0, 3.0f0)) === Float32
    @test eltype(GIG{Float32}) === Float32
    @test all(params(GIG(0.7; η=2.0, ω=3.0)) .≈ (0.7, 6.0, 1.5))

    @test_throws DomainError GIG(1.0, -1.0, 1.0)
    @test_throws DomainError GIG(1.0, 1.0, -1.0)
    @test_throws DomainError GIG(0.0, 0.0, 1.0)
    @test_throws DomainError GIG(-1.0, 0.0, 1.0)
    @test_throws DomainError GIG(0.0, 1.0, 0.0)
    @test_throws DomainError GIG(1.0, 1.0, 0.0)
    @test_throws DomainError GIG(1.0, 0.0, 0.0)
    @test_throws DomainError GIG(NaN, 1.0, 1.0)
    @test_throws DomainError GIG(1.0, Inf, 1.0)
    @test_throws DomainError GIG(1.0; η=0.0, ω=1.0)
    @test_throws DomainError GIG(1.0; η=1.0, ω=-1.0)
    @test GIG(1.0, -1.0, 1.0; check_args=false).χ == -1

    d32 = convert(GIG{Float32}, d)
    @test params(d32) === (-2.0f0, 1.5f0, 0.8f0)
    @test convert(GIG{Float64}, d) === d
    @test convert(GIG{Float32}, -2.0, 1.5, 0.8) === d32

    @test (minimum(d), maximum(d)) == (0.0, Inf)
    @test insupport(d, 1.0) && !insupport(d, -1.0)
end

# Integrate g(x) f(x) over x > 0 as an integral over log(x), in pieces around the mode of log(X)
function expectation(g, d)
    λ, χ, ψ = params(d)
    s = hypot(λ, sqrt(χ * ψ))
    center = λ ≥ 0 ? log((λ + s) / ψ) : log(χ / (s - λ))
    logf(t) = logpdf(d, exp(t)) + t
    width = 1 / sqrt(s + 1e-3)
    lower, upper = center - width, center + width
    while logf(lower) > logf(center) - 60
        lower -= width
    end
    while logf(upper) + 2(upper - center) > logf(center) - 60 # the largest g is x²
        upper += width
    end
    points = range(lower, upper; length=21)
    return sum(quadgk(t -> g(exp(t)) * exp(logf(t)), a, b; rtol=1e-12)[1]
               for (a, b) in zip(points, points[2:end]))
end

@testset "Density and moments, λ = $λ, ω = $ω" for
        λ in (0, 0.1, 0.5, -0.5, 1, -1, -1.5, 2, -2, -2.7, 7.3, -24.5, 120, -217, -499.5),
        ω in (1e-6, 1e-2, 0.4, 1, 7, 300, 1e4)
    d = GIG(λ; η=1.7, ω=ω)
    m, v = mean(d), var(d)
    @test expectation(x -> 1, d) ≈ 1 rtol = 1e-10
    @test expectation(x -> x / m, d) ≈ 1 rtol = 1e-10
    @test expectation(x -> (x - m)^2 / v, d) ≈ 1 rtol = 1e-8
    @test std(d) ≈ sqrt(v)
    @test pdf(d, m) == exp(logpdf(d, m))
    # 1/X ~ GIG(-λ, ψ, χ)
    λ, χ, ψ = params(d)
    @test logpdf(d, m) ≈ logpdf(GIG(-λ, ψ, χ), 1 / m) - 2log(m) rtol = 1e-11 atol = 1e-11
    # The mode, as a maximum
    x = mode(d)
    @test logpdf(d, x) ≥ max(logpdf(d, x * (1 - 1e-4)), logpdf(d, x * (1 + 1e-4)))
end

@testset "Boundary cases" begin
    for λ in (0.3, 1.0, 2.5, 300.0), scale in (1e-3, 1.0, 50.0)
        gamma, d = Gamma(λ, 2 / scale), GIG(λ, 0.0, scale)
        inversegamma, dinv = InverseGamma(λ, scale / 2), GIG(-λ, scale, 0.0)
        for (dist, reference) in ((d, gamma), (dinv, inversegamma))
            @test mean(dist) ≈ mean(reference)
            @test var(dist) ≈ var(reference)
            for p in (0.01, 0.5, 0.99)
                x = quantile(reference, p)
                @test logpdf(dist, x) ≈ logpdf(reference, x)
                @test cdf(dist, x) ≈ cdf(reference, x)
                @test ccdf(dist, x) ≈ ccdf(reference, x)
            end
        end
        λ ≥ 1 && @test mode(d) ≈ mode(gamma) atol = 1e-12
        @test mode(dinv) ≈ mode(inversegamma)
        # Continuity at the boundary
        near = GIG(λ, 1e-200, scale)
        λ ≥ 1 && @test logpdf(near, mean(gamma)) ≈ logpdf(gamma, mean(gamma))
        λ ≥ 1 && @test mean(near) ≈ mean(gamma)
        λ ≥ 1 && @test var(near) ≈ var(gamma)
    end
    @test mode(GIG(0.5, 0.0, 1.0)) == 0
    @test logpdf(GIG(2.0, 0.0, 1.0), -1.0) == -Inf
end

@testset "Inverse Gaussian, λ = -1/2" begin
    for (χ, ψ) in ((1.5, 0.8), (1e-3, 2.0), (200.0, 5.0), (3.0, 1e-6))
        d, reference = GIG(-0.5, χ, ψ), InverseGaussian(sqrt(χ / ψ), χ)
        @test mean(d) ≈ mean(reference)
        @test var(d) ≈ var(reference)
        @test mode(d) ≈ mode(reference) rtol = 1e-6
        for x in mean(d) .* (0.01, 0.3, 1.0, 2.0, 10.0)
            @test logpdf(d, x) ≈ logpdf(reference, x)
            @test cdf(d, x) ≈ cdf(reference, x) atol = 1e-10
            @test ccdf(d, x) ≈ ccdf(reference, x) atol = 1e-10
        end
    end
end

@testset "cdf, λ = $λ, ω = $ω" for λ in (0, 0.2, -0.7, 3, -250), ω in (1e-8, 0.1, 2, 500)
    d = GIG(λ; η=0.6, ω=ω)
    m, sd = mean(d), std(d)
    points = sort([m * 1e-3, mode(d), m, m + 3sd])
    @test issorted(cdf.(d, points))
    for (a, b) in zip(points, points[2:end])
        a < b || continue
        integral, _ = quadgk(t -> pdf(d, exp(t)) * exp(t), range(log(a), log(b); length=30)...; rtol=1e-11)
        @test cdf(d, b) - cdf(d, a) ≈ integral atol = 1e-9
    end
    for x in points
        @test cdf(d, x) + ccdf(d, x) ≈ 1
        # 1/X ~ GIG(-λ, ψ, χ)
        λ, χ, ψ = params(d)
        @test ccdf(GIG(-λ, ψ, χ), 1 / x) ≈ cdf(d, x) rtol = 1e-8
    end
end

@testset "Edge values" begin
    d = GIG(-2.0, 1.5, 0.8)
    @test logpdf(d, 0.0) == logpdf(d, -1.0) == logpdf(d, Inf) == -Inf
    @test isnan(logpdf(d, NaN)) && isnan(cdf(d, NaN))
    @test cdf(d, 0.0) == cdf(d, -1.0) == 0 && cdf(d, Inf) == 1
    @test ccdf(d, 0.0) == ccdf(d, -1.0) == 1 && ccdf(d, Inf) == 0
    @test 0 < ccdf(d, 1000.0) < 1e-150   # where 1 - cdf is 0
end

@testset "Large |λ|, as for a variance given many observations" begin
    # σ² | ν ~ GIG((1 - S)/2, χ, 1/B²)
    for S in (50, 435, 1000), χ in (1e-6, 1e-2, 10.0), B in (0.1, 1, 10)
        d = GIG((1 - S) / 2, χ, 1 / B^2)
        @test isfinite(logpdf(d, mode(d)))
        @test expectation(x -> 1, d) ≈ 1 rtol = 1e-10
        @test expectation(x -> x / mean(d), d) ≈ 1 rtol = 1e-10
        @test expectation(x -> (x - mean(d))^2 / var(d), d) ≈ 1 rtol = 1e-8
    end
end

@testset "Types" begin
    d, d32 = GIG(-2.0, 1.5, 0.8), GIG(-2.0f0, 1.5f0, 0.8f0)
    boundary = GIG(2.0, 0.0, 0.8), GIG(-3.0, 0.8, 0.0)
    for f in (mean, var, std, mode)
        @test @inferred(f(d)) isa Float64
        @test @inferred(f(d32)) isa Float32
        @test f(d32) ≈ f(d) rtol = 1e-6
        @test all(@inferred(f(b)) isa Float64 for b in boundary)
    end
    for f in (logpdf, pdf, cdf, ccdf)
        @test @inferred(f(d, 1.2)) isa Float64
        @test @inferred(f(d, 1)) isa Float64
        @test @inferred(f(d32, 1.2f0)) isa Float32
        @test f(d32, 1.2f0) ≈ f(d, 1.2) rtol = 1e-6
        @test all(@inferred(f(b, 1.2)) isa Float64 for b in boundary)
    end
end
