# Rejection sampling with a uniformly bounded rejection constant, with the three parameter regimes of
#
#   Hörmann, W. and Leydold, J. (2014). Generating generalized inverse Gaussian random variates.
#   Statistics and Computing 24, 547-557.
#
# If X ~ GIG(λ, χ, ψ) then 1/X ~ GIG(-λ, ψ, χ), so it is enough to sample Y ~ GIG(ν, χ, ψ) with ν = |λ| ≥ 0,
# with χ and ψ swapped when λ < 0. The samplers below draw Y and return X = Y or X = 1/Y.
#
# The two ratio-of-uniforms samplers work with y = Y/mode(Y). With a = ν - 1, ω = √(χψ) and
#
#   A = (√(a² + ω²) + a)/2,   B = (√(a² + ω²) - a)/2,
#
# the mode of Y is 2A/ψ = χ/(2B), and the log density of y relative to its maximum at y = 1 is
#
#   ℓ(y) = a log(y) - A(y - 1) - B(1/y - 1),   where a = A - B.
#
# A, B and ℓ do not overflow or cancel, whatever the values of ν and ω.

abstract type GIGSampler <: Sampleable{Univariate,Continuous} end

# ℓ(1 + δ)
logratio(A, B, δ) = A * (log1p(δ) - δ) + B * (δ / (1 + δ) - log1p(δ))

# A and B, without cancellation when ω is small
function modeconstants(ν, ω)
    a = ν - 1
    s = hypot(a, ω)
    large = (s + abs(a)) / 2
    small = iszero(large) ? large : ω / 2 * (ω / 2 / large) # AB = ω²/4
    return a ≥ 0 ? (large, small) : (small, large)
end

"Ratio-of-uniforms with mode shift, for ν > 1 or ω > 1 (Algorithm 3 of the paper)."
struct ShiftedRoUSampler <: GIGSampler
    A::Float64
    B::Float64
    vmin::Float64
    vmax::Float64
    scale::Float64      # mode(Y), or 1/mode(Y) if reciprocal
    reciprocal::Bool
end

function ShiftedRoUSampler(ν, χ, ψ, reciprocal)
    A, B = modeconstants(ν, concentration(χ, ψ))
    # The bounds are the extremes of v(δ) = δ exp(ℓ(1 + δ)/2) over δ = y - 1. The extreme points are
    # δ = 1/t for the largest and the smallest root of 2t(1 + t)² - (A + B)t - A = 0. The third root is in
    # (-1, 0), which is outside the support. All roots are real.
    C = A + B
    r = sqrt(C / 6 + 1 / 9)
    θ = acos(clamp((A / 2 - C / 3 + 2 / 27) / r^2 / 2r, -1.0, 1.0)) / 3
    v(t) = exp(logratio(A, B, 1 / t) / 2) / t
    tmax = 2r * cos(θ) - 2 / 3
    # Newton steps, since tmax loses relative accuracy when it is close to zero
    for _ in 1:(tmax < 1 ? 2 : 0)
        tmax -= (2tmax * (1 + tmax)^2 - C * tmax - A) / (2(1 + tmax) * (1 + 3tmax) - C)
    end
    vmax = v(tmax)
    # -1 is always a valid bound, and almost the sharp one when A is small
    vmin = A < 1e-3 ? -1.0 : v(-2r * cos(π / 3 - θ) - 2 / 3)
    scale = gigmode(ν, χ, ψ)
    return ShiftedRoUSampler(A, B, vmin, vmax, reciprocal ? inv(scale) : scale, reciprocal)
end

function rand(rng::AbstractRNG, s::ShiftedRoUSampler)
    while true
        u = 1 - rand(rng) # in (0, 1]
        δ = (s.vmin + (s.vmax - s.vmin) * rand(rng)) / u
        if δ > -1 && 2log(u) ≤ logratio(s.A, s.B, δ)
            return s.reciprocal ? s.scale / (1 + δ) : s.scale * (1 + δ)
        end
    end
end

"Ratio-of-uniforms without mode shift, for 0 ≤ ν ≤ 1 and min(1/2, 2√(1 - ν)/3) ≤ ω ≤ 1 (Algorithm 2)."
struct RoUSampler <: GIGSampler
    A::Float64
    B::Float64
    vmax::Float64
    scale::Float64      # mode(Y), or 1/mode(Y) if reciprocal
    reciprocal::Bool
end

function RoUSampler(ν, χ, ψ, reciprocal)
    ω = concentration(χ, ψ)
    A, B = modeconstants(ν, ω)
    # y² exp(ℓ(y)) is proportional to the density with ν + 2 in place of ν, so its maximum is at that mode
    δmax = first(modeconstants(ν + 2, ω)) / A - 1
    vmax = (1 + δmax) * exp(logratio(A, B, δmax) / 2)
    scale = gigmode(ν, χ, ψ)
    return RoUSampler(A, B, vmax, reciprocal ? inv(scale) : scale, reciprocal)
end

function rand(rng::AbstractRNG, s::RoUSampler)
    while true
        u = 1 - rand(rng)
        y = s.vmax * (1 - rand(rng)) / u
        if 2log(u) ≤ logratio(s.A, s.B, y - 1)
            return s.reciprocal ? s.scale / y : s.scale * y
        end
    end
end

"""
Rejection from a hat function in three parts, for 0 ≤ ν < 1 and ω < min(1/2, 2√(1 - ν)/3)
(Algorithm 1).

With z = Y(1 - ν)/χ the density is proportional to g(z) = z^(ν-1) exp(-cz - b/z), where b = (1 - ν)/2 and
c = ω²/(4b). The hat function is

* the maximum of g on (0, 1), which contains the mode
* z^(ν-1) exp(-ω) on (1, 1/c), since cz + b/z ≥ 2√(bc) = ω
* c^(1-ν) exp(-cz) on (1/c, ∞), since z^(ν-1) is decreasing.

The areas of the parts are multiplied by c^ν to avoid overflow, and w = cz = ψY/2 is used in the last two.
"""
struct ThreePartSampler <: GIGSampler
    ν::Float64
    ω::Float64
    b::Float64
    c::Float64
    logc::Float64
    logmax::Float64     # log of the maximum of g
    area1::Float64
    area2::Float64
    area3::Float64
    scale1::Float64     # Y/z for the first part, or its inverse if reciprocal
    scale2::Float64     # Y/w for the other parts, or its inverse if reciprocal
    reciprocal::Bool
end

function ThreePartSampler(ν, χ, ψ, reciprocal)
    ω = concentration(χ, ψ)
    b = (1 - ν) / 2
    logc = 2log(ω) - log(4b)
    c = exp(logc)
    zmode = b / last(modeconstants(ν, ω))
    logmax = (ν - 1) * log(zmode) - c * zmode - b / zmode
    area1 = exp(logmax + ν * logc)
    area2 = exp(-ω) * (ν * -logc < eps() ? -logc : -expm1(ν * logc) / ν)
    area3 = exp(-1)
    scale1, scale2 = χ / 2b, 2 / ψ
    if reciprocal
        scale1, scale2 = 2b / χ, ψ / 2
    end
    return ThreePartSampler(ν, ω, b, c, logc, logmax, area1, area2, area3, scale1, scale2, reciprocal)
end

function rand(rng::AbstractRNG, s::ThreePartSampler)
    (; ν, ω, b, c, logc) = s
    while true
        part = rand(rng) * (s.area1 + s.area2 + s.area3)
        u = rand(rng)
        logu = log(1 - rand(rng))
        if part < s.area1
            z = 1 - u
            if logu ≤ (ν - 1) * log(z) - c * z - b / z - s.logmax
                return s.reciprocal ? s.scale1 / z : s.scale1 * z
            end
        else
            if part < s.area1 + s.area2
                # Density proportional to z^(ν-1) on (1, 1/c)
                logw = ν * -logc < eps() ? u * logc : log1p(u * expm1(ν * logc)) / ν
                w = exp(logw)
                accept = logu ≤ ω - w - b * exp(logc - logw)
            else
                w = 1 - log(1 - u)
                accept = logu ≤ (ν - 1) * log(w) - b * c / w
            end
            accept && return s.reciprocal ? s.scale2 / w : s.scale2 * w
        end
    end
end

"The boundary cases χ = 0 (gamma) and ψ = 0 (inverse gamma)."
struct GammaCaseSampler <: GIGSampler
    gamma::Gamma{Float64}
    scale::Float64
    reciprocal::Bool
end

function rand(rng::AbstractRNG, s::GammaCaseSampler)
    g = rand(rng, s.gamma)
    return s.reciprocal ? s.scale / g : s.scale * g
end

# Call f on the sampler for d. The type of the sampler depends on the parameter values, so going through a
# function keeps rand(rng, d) type stable
function withsampler(f, d::GeneralizedInverseGaussian)
    λ, χ, ψ = float64params(d)
    isgamma(d) && return f(GammaCaseSampler(Gamma(λ), 2 / ψ, false))
    isinversegamma(d) && return f(GammaCaseSampler(Gamma(-λ), χ / 2, true))
    ν = abs(λ)
    reciprocal = λ < 0
    if reciprocal
        χ, ψ = ψ, χ
    end
    ω = concentration(χ, ψ)
    if ν > 1 || ω > 1
        return f(ShiftedRoUSampler(ν, χ, ψ, reciprocal))
    elseif ω ≥ min(1 / 2, 2sqrt(1 - ν) / 3)
        return f(RoUSampler(ν, χ, ψ, reciprocal))
    else
        return f(ThreePartSampler(ν, χ, ψ, reciprocal))
    end
end

"""
    sampler(d::GeneralizedInverseGaussian)

Return a sampler with the constants of the rejection algorithm precomputed, for many draws from the same
distribution. `rand(d, n)` uses it automatically.
"""
sampler(d::GeneralizedInverseGaussian) = withsampler(identity, d)

"""
    rand([rng::AbstractRNG,] d::GeneralizedInverseGaussian[, n::Integer])

Draw random numbers from `d`, by rejection sampling with the parameter regimes of Hörmann and Leydold (2014).
"""
rand(rng::AbstractRNG, d::GeneralizedInverseGaussian{T}) where {T} =
    float(T)(withsampler(s -> rand(rng, s), d)::Float64)
