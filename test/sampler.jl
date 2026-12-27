using GeneralizedInverseGaussianDistribution, Distributions, StableRNGs, Statistics, Test
using GeneralizedInverseGaussianDistribution: ShiftedRoUSampler, RoUSampler, ThreePartSampler,
    GammaCaseSampler, logbesselkx, logratio, gigmode
using HypothesisTests: ExactOneSampleKSTest, ApproximateTwoSampleKSTest, OneSampleADTest, pvalue

# With fixed seeds the tests are deterministic. The limits are for around 300 tests in total.
const PMIN = 1e-5
const ZMAX = 5

function testmoments(d, x)
    n = length(x)
    m, v = mean(d), var(d)
    @test abs(mean(x) - m) / sqrt(v / n) < ZMAX
    squares = abs2.(x .- m)
    @test abs(mean(squares) - v) / (std(squares) / sqrt(n)) < ZMAX
end

REGIMES = [
    (ShiftedRoUSampler, [(1.0 + 1e-9, 1e-7), (1.001, 0.03), (1.5, 1e-5), (0, 1.1), (0.4, 3), (1, 50), (3, 0.5),
        (30, 1e-3), (30, 40), (217, 0.01), (500, 1e4)]),
    (RoUSampler, [(0, 0.5), (0, 1), (0.3, 0.6), (0.8, 0.4), (0.99, 0.1), (1, 1), (1, 1e-4)]),
    (ThreePartSampler, [(0, 0.49), (0, 1e-3), (0, 1e-40), (0.01, 0.1), (0.5, 0.3), (0.5, 1e-8), (0.9, 0.2), (0.99, 1e-3)]),
]

@testset "$(nameof(S)), λ = $λ, ω = $ω" for
        (S, parameters) in REGIMES, (ν, ω) in parameters, λ in unique((ν, -ν))
    d = GIG(λ; η=2.5, ω=ω)
    @test sampler(d) isa S
    x = rand(StableRNG(1), d, 200_000)
    @test all(isfinite, x) && all(>(0), x)
    # With very heavy tails, the sample variance is not close to normal
    ω ≥ 1e-3 && (λ > -0.1 || λ < -4 || ω > 0.1) && testmoments(d, x)
    # One-sample tests against the numerical cdf
    probabilities = cdf.(d, x[1:10_000])
    @test pvalue(ExactOneSampleKSTest(probabilities, Uniform())) > PMIN
    @test pvalue(OneSampleADTest(probabilities, Uniform())) > PMIN
end

# The rejection constant is the area of the hat function (or of the rectangle, over 1/2 of the area under the
# density for ratio-of-uniforms) over the area under the density
logarea(ν, ω) = log(2) + logbesselkx(ν, ω) - ω # of x^(ν-1) exp(-ω(x + 1/x)/2)
function rejectionconstant(s::Union{ShiftedRoUSampler,RoUSampler}, ν, ω)
    m = gigmode(ν, ω, ω)
    logdensity = logarea(ν, ω) - ν * log(m) + ω * (m + 1 / m) / 2 # of y = x/m, relative to its maximum
    width = s isa RoUSampler ? s.vmax : s.vmax - s.vmin
    return 2width / exp(logdensity)
end
rejectionconstant(s::ThreePartSampler, ν, ω) =
    (s.area1 + s.area2 + s.area3) / exp(logarea(ν, ω) + ν * (log(1 - ν) - log(ω) + s.logc))

@testset "Rejection constant" begin
    for ν in [0; 1e-12; 1e-3; 0.05:0.05:0.95; 0.999; 1; 1 + 1e-12; 1.001; 1.2; 2; 5; 50; 1e3; 1e6],
        ω in exp10.([-100; -30; -12:0.25:5])
        constant = rejectionconstant(sampler(GIG(ν, ω, ω)), ν, ω)
        @test 1 ≤ constant < 1.55
    end
end

@testset "Bounds of the ratio-of-uniforms rectangle" begin
    for ν in (0, 0.5, 0.95, 1, 1 + 1e-9, 1.01, 2, 40, 1e4), ω in exp10.(-8:0.5:5)
        s = sampler(GIG(ν, ω, ω))
        s isa ThreePartSampler && continue
        shift = s isa ShiftedRoUSampler
        δ = [-exp10.(-10:0.001:-1e-3); expm1.(-exp10.(0:0.01:4)); exp10.(-10:0.001:12)]
        filter!(>(-1), δ)
        v = @. (shift ? δ : 1 + δ) * exp(logratio(s.A, s.B, δ) / 2)
        @test maximum(v) ≤ s.vmax * (1 + 1e-10)
        shift && @test minimum(v) ≥ s.vmin * (1 + 1e-10)
    end
end

# The setup steps as written in Hörmann and Leydold (2014), for X ~ GIG(λ, β, β)
g(x, λ, β) = x^(λ - 1) * exp(-β / 2 * (x + 1 / x))
papermode(λ, β) = β / (sqrt((1 - λ)^2 + β^2) + 1 - λ)

@testset "Setup as in Algorithms 1-3 of the paper" begin
    # Algorithm 1: rejection from the three-part hat
    for λ in (0, 0.01, 0.3, 0.5, 0.9), β in (1e-4, 0.01, 0.1, 0.2)
        s = sampler(GIG(λ, β, β))
        @test s isa ThreePartSampler
        x₀ = β / (1 - λ)
        xstar = max(x₀, 2 / β)
        A₁ = g(papermode(λ, β), λ, β) * x₀
        k₂ = exp(-β)
        A₂ = λ == 0 ? k₂ * log(2 / β^2) : k₂ * ((2 / β)^λ - x₀^λ) / λ
        A₃ = 2xstar^(λ - 1) * exp(-xstar * β / 2) / β
        @test [s.area1, s.area2, s.area3] / s.area3 ≈ [A₁, A₂, A₃] / A₃ rtol = 1e-10
        @test s.scale1 ≈ x₀          # the end points of the parts
        @test s.scale2 ≈ 2 / β ≈ xstar
    end
    # Algorithm 2: ratio-of-uniforms without mode shift. Here v is divided by m √g(m)
    for (λ, β) in ((0, 0.5), (0, 1), (0.3, 0.7), (0.8, 0.35), (0.99, 0.1), (1, 0.01), (1, 1))
        s = sampler(GIG(λ, β, β))
        @test s isa RoUSampler
        m = papermode(λ, β)
        x₊ = ((1 + λ) + sqrt((1 + λ)^2 + β^2)) / β
        @test s.scale ≈ m
        @test s.vmax ≈ x₊ * sqrt(g(x₊, λ, β)) / (m * sqrt(g(m, λ, β)))
    end
    # Algorithm 3: ratio-of-uniforms with mode shift, by Cardano's formula
    for (λ, β) in ((1.2, 0.5), (2, 1), (5, 0.3), (30, 10), (0, 1.5), (0.5, 4), (1, 20))
        s = sampler(GIG(λ, β, β))
        @test s isa ShiftedRoUSampler
        m = (sqrt((λ - 1)^2 + β^2) + λ - 1) / β
        a, b, c = -2(λ + 1) / β - m, 2(λ - 1) / β * m - 1, m
        p, q = b - a^2 / 3, 2a^3 / 27 - a * b / 3 + c
        ϕ = acos(-q / 2 * sqrt(-27 / p^3))
        x₋ = sqrt(-4p / 3) * cos(ϕ / 3 + 4π / 3) - a / 3
        x₊ = sqrt(-4p / 3) * cos(ϕ / 3) - a / 3
        @test s.scale ≈ m
        @test s.vmin ≈ (x₋ - m) * sqrt(g(x₋, λ, β) / g(m, λ, β)) / m rtol = 1e-7
        @test s.vmax ≈ (x₊ - m) * sqrt(g(x₊, λ, β) / g(m, λ, β)) / m rtol = 1e-7
    end
end

@testset "Boundary cases" begin
    for (d, reference) in ((GIG(0.4, 0, 3), Gamma(0.4, 2 / 3)), (GIG(20, 0, 3), Gamma(20, 2 / 3)),
        (GIG(-0.4, 3, 0), InverseGamma(0.4, 3 / 2)), (GIG(-20, 3, 0), InverseGamma(20, 3 / 2)))
        @test sampler(d) isa GammaCaseSampler
        x = rand(StableRNG(2), d, 100_000)
        @test pvalue(ExactOneSampleKSTest(x[1:10_000], reference)) > PMIN
        abs(d.λ) > 1 && testmoments(d, x)
    end
end

@testset "Reciprocal property" begin
    for (λ, χ, ψ) in ((2.0, 1.5, 0.8), (0.3, 0.01, 2.0), (0.8, 0.5, 0.6))
        x = rand(StableRNG(3), GIG(λ, χ, ψ), 100_000)
        y = 1 ./ rand(StableRNG(4), GIG(-λ, ψ, χ), 100_000)
        @test pvalue(ApproximateTwoSampleKSTest(x, y)) > PMIN
    end
end

@testset "Large |λ|, as for a variance given many observations" begin
    for S in (50, 435, 1000), χ in (1e-6, 1e-2, 10.0), B in (0.1, 1, 10)
        d = GIG((1 - S) / 2, χ, 1 / B^2)
        testmoments(d, rand(StableRNG(5), d, 100_000))
    end
end

@testset "Extreme parameters" begin
    for λ in (0, 1e-300, 0.5, 0.99, 1, 1 + 1e-15, 2, 1e8), χ in (1e-300, 1e-100, 1.0, 1e100, 1e300),
        ψ in (1e-300, 1e-100, 1.0, 1e100, 1e300), sign in (1, -1)
        x = rand(StableRNG(6), GIG(sign * λ, χ, ψ), 100)
        @test !any(isnan, x) && all(≥(0), x)
    end
end

allocations(rng, s) = @allocated rand(rng, s)

@testset "Interface" begin
    rng = StableRNG(7)
    for d in (GIG(-2.0, 1.5, 0.8), GIG(0.5, 0.9, 0.8), GIG(0.5, 0.01, 0.8), GIG(2.0, 0.0, 1.0), GIG(-2.0, 1.0, 0.0))
        @test @inferred(rand(rng, d)) isa Float64
        d32 = convert(GIG{Float32}, d)
        @test @inferred(rand(rng, d32)) isa Float32
        @test rand(rng, d32, 3) isa Vector{Float32}
        s = sampler(d)
        @test @inferred(rand(rng, s)) isa Float64
        allocations(rng, s)
        allocations(rng, d)
        @test allocations(rng, s) == 0
        @test allocations(rng, d) == 0
        @test rand(StableRNG(8), d) == rand(StableRNG(8), s)
        @test size(rand(rng, d, 2, 3)) == (2, 3)
    end
    @test rand(GIG(-2.0, 1.5, 0.8)) > 0
end
