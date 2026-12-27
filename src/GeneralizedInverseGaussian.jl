"""
    GeneralizedInverseGaussian(λ, χ, ψ)
    GeneralizedInverseGaussian(λ; η, ω)
    GIG(λ, χ, ψ)

The *generalized inverse Gaussian distribution* with density

```math
f(x) = \\frac{(\\psi/\\chi)^{\\lambda/2}}{2 K_\\lambda(\\sqrt{\\chi\\psi})} x^{\\lambda-1}
       \\exp\\left\\{-\\frac{1}{2}\\left(\\frac{\\chi}{x} + \\psi x\\right)\\right\\}, \\quad x > 0,
```

where ``K_\\lambda`` is the modified Bessel function of the second kind. The parameters are
``\\lambda \\in \\mathbb{R}``, ``\\chi \\geq 0`` and ``\\psi \\geq 0``, where

* ``\\chi = 0`` requires ``\\lambda > 0`` and is the `Gamma` distribution with shape ``\\lambda`` and rate ``\\psi/2``
* ``\\psi = 0`` requires ``\\lambda < 0`` and is the `InverseGamma` distribution with shape ``-\\lambda`` and scale ``\\chi/2``.

The keyword form uses the scale ``\\eta = \\sqrt{\\chi/\\psi}`` and the concentration
``\\omega = \\sqrt{\\chi\\psi}``, both positive, so that ``X = \\eta Y`` with
``Y \\sim \\mathrm{GIG}(\\lambda, \\omega, \\omega)``.

`GIG` is a short alias for `GeneralizedInverseGaussian`.

```julia
d = GIG(-2.0, 1.5, 0.8)

params(d)          # Get the parameters, i.e. (λ, χ, ψ)
mean(d), var(d)    # Mean and variance
logpdf(d, 1.2)     # Log density at x = 1.2
rand(d, 10)        # 10 random draws
```

External links

* [Generalized inverse Gaussian distribution on Wikipedia](https://en.wikipedia.org/wiki/Generalized_inverse_Gaussian_distribution)
"""
struct GeneralizedInverseGaussian{T<:Real} <: ContinuousUnivariateDistribution
    λ::T
    χ::T
    ψ::T
    GeneralizedInverseGaussian{T}(λ, χ, ψ) where {T<:Real} = new{T}(λ, χ, ψ)
end

const GIG = GeneralizedInverseGaussian

function GeneralizedInverseGaussian(λ::T, χ::T, ψ::T; check_args::Bool=true) where {T<:Real}
    @check_args(
        GeneralizedInverseGaussian,
        (λ, isfinite(λ)),
        (χ, isfinite(χ) && χ ≥ zero(χ)),
        (ψ, isfinite(ψ) && ψ ≥ zero(ψ)),
        (χ, χ > zero(χ) || λ > zero(λ), "χ = 0 requires λ > 0."),
        (ψ, ψ > zero(ψ) || λ < zero(λ), "ψ = 0 requires λ < 0."),
    )
    return GeneralizedInverseGaussian{T}(λ, χ, ψ)
end

GeneralizedInverseGaussian(λ::Real, χ::Real, ψ::Real; check_args::Bool=true) =
    GeneralizedInverseGaussian(promote(λ, χ, ψ)...; check_args=check_args)
GeneralizedInverseGaussian(λ::Integer, χ::Integer, ψ::Integer; check_args::Bool=true) =
    GeneralizedInverseGaussian(float(λ), float(χ), float(ψ); check_args=check_args)

function GeneralizedInverseGaussian(λ::Real; η::Real, ω::Real, check_args::Bool=true)
    @check_args GeneralizedInverseGaussian (η, η > zero(η)) (ω, ω > zero(ω))
    return GeneralizedInverseGaussian(λ, ω * η, ω / η; check_args=check_args)
end

@distr_support GeneralizedInverseGaussian 0.0 Inf

Base.eltype(::Type{GeneralizedInverseGaussian{T}}) where {T} = T

#### Conversions
Base.convert(::Type{GeneralizedInverseGaussian{T}}, λ::Real, χ::Real, ψ::Real) where {T<:Real} =
    GeneralizedInverseGaussian{T}(T(λ), T(χ), T(ψ))
Base.convert(::Type{GeneralizedInverseGaussian{T}}, d::GeneralizedInverseGaussian) where {T<:Real} =
    GeneralizedInverseGaussian{T}(T(d.λ), T(d.χ), T(d.ψ))
Base.convert(::Type{GeneralizedInverseGaussian{T}}, d::GeneralizedInverseGaussian{T}) where {T<:Real} = d

#### Parameters
params(d::GeneralizedInverseGaussian) = (d.λ, d.χ, d.ψ)
partype(::GeneralizedInverseGaussian{T}) where {T} = T

# The computations are in Float64, and the results are rounded to the type of the parameters
float64params(d::GeneralizedInverseGaussian) = Float64.(params(d))

concentration(χ, ψ) = sqrt(χ) * sqrt(ψ) # √(χψ) without overflow or underflow of χψ

#### Boundary cases
isgamma(d::GeneralizedInverseGaussian) = iszero(d.χ)
isinversegamma(d::GeneralizedInverseGaussian) = iszero(d.ψ)
gammacase(d::GeneralizedInverseGaussian) = Gamma(d.λ, 2 / d.ψ; check_args=false)
inversegammacase(d::GeneralizedInverseGaussian) = InverseGamma(-d.λ, d.χ / 2; check_args=false)

#### Statistics
"""
    mean(d::GeneralizedInverseGaussian)

Compute the mean of `d`, which is ``\\eta K_{\\lambda+1}(\\omega)/K_\\lambda(\\omega)`` with
``\\eta = \\sqrt{\\chi/\\psi}`` and ``\\omega = \\sqrt{\\chi\\psi}``.
"""
function mean(d::GeneralizedInverseGaussian{T}) where {T}
    isgamma(d) && return float(T)(mean(gammacase(d)))
    isinversegamma(d) && return float(T)(mean(inversegammacase(d)))
    λ, χ, ψ = float64params(d)
    ω = concentration(χ, ψ)
    return float(T)(λ > -1 ? besselkratio(λ, ω) / ψ : χ / besselkratio(-λ - 1, ω))
end

"""
    var(d::GeneralizedInverseGaussian)

Compute the variance of `d`.
"""
function var(d::GeneralizedInverseGaussian{T}) where {T}
    isgamma(d) && return float(T)(var(gammacase(d)))
    isinversegamma(d) && return float(T)(var(inversegammacase(d)))
    λ, χ, ψ = float64params(d)
    ω = concentration(χ, ψ)
    λ > -1 && return float(T)(besselkratio_increment(λ, ω) / ψ / ψ)
    # The moments of 1/Y for Y ~ GIG(-λ, ψ, χ)
    ν = -λ - 2
    m₁ = χ / besselkratio(ν + 1, ω)
    m₂ = χ / besselkratio(ν, ω)
    return float(T)(besselkratio_increment(ν, ω) * (m₁ / χ)^2 * m₂^2)
end

"""
    std(d::GeneralizedInverseGaussian)

Compute the standard deviation of `d`.
"""
std(d::GeneralizedInverseGaussian) = sqrt(var(d))

"""
    mode(d::GeneralizedInverseGaussian)

Compute the mode of `d`, which is ``(\\lambda - 1 + \\sqrt{(\\lambda-1)^2 + \\chi\\psi})/\\psi``.
"""
mode(d::GeneralizedInverseGaussian{T}) where {T} = float(T)(gigmode(float64params(d)...))

function gigmode(λ, χ, ψ)
    a = λ - 1
    s = hypot(a, concentration(χ, ψ))
    iszero(s) && return s # λ = 1 and χ = 0, the exponential distribution
    return a ≥ 0 ? (a + s) / ψ : χ / (s - a)
end

#### Evaluation
"""
    logpdf(d::GeneralizedInverseGaussian, x::Real)

Compute the logarithm of the density of `d` at `x`.
"""
function logpdf(d::GeneralizedInverseGaussian{T}, x::Real) where {T}
    R = float(promote_type(T, typeof(x)))
    isgamma(d) && return R(logpdf(gammacase(d), x))
    0 < x < Inf || return isnan(x) ? R(NaN) : R(-Inf)
    isinversegamma(d) && return R(logpdf(inversegammacase(d), x))
    λ, χ, ψ = float64params(d)
    # exp(-ω) is moved from the Bessel function to the exponent, which gives a square:
    # (χ/x + ψx)/2 - ω = (√(χ/x) - √(ψx))²/2
    logconst = -log(2) - logbesselkx(λ, concentration(χ, ψ))
    logy = log(x) - (log(χ) - log(ψ)) / 2
    return R(logconst + λ * logy - log(x) - (sqrt(χ / x) - sqrt(ψ * x))^2 / 2)
end

"""
    pdf(d::GeneralizedInverseGaussian, x::Real)

Compute the density of `d` at `x`.
"""
pdf(d::GeneralizedInverseGaussian, x::Real) = exp(logpdf(d, x))

"""
    cdf(d::GeneralizedInverseGaussian, x::Real)

Compute the cdf of `d` at `x`. There is no closed form, so the density of `log(X)` is integrated
numerically with QuadGK.jl, over the side of `x` that does not contain its mode.
"""
function cdf(d::GeneralizedInverseGaussian{T}, x::Real) where {T}
    R = float(promote_type(T, typeof(x)))
    isgamma(d) && return R(cdf(gammacase(d), x))
    isinversegamma(d) && return R(cdf(inversegammacase(d), x))
    return R(tailprobability(d, x, -1))
end

"""
    ccdf(d::GeneralizedInverseGaussian, x::Real)

Compute the complementary cdf of `d` at `x`, by numerical integration as in [`cdf`](@ref). It is accurate
also when it is close to zero.
"""
function ccdf(d::GeneralizedInverseGaussian{T}, x::Real) where {T}
    R = float(promote_type(T, typeof(x)))
    isgamma(d) && return R(ccdf(gammacase(d), x))
    isinversegamma(d) && return R(ccdf(inversegammacase(d), x))
    return R(tailprobability(d, x, 1))
end

# P(X ≤ x) for side = -1 and P(X ≥ x) for side = 1
function tailprobability(d, x, side)
    isnan(x) && return NaN
    x ≤ 0 && return side < 0 ? 0.0 : 1.0
    isinf(x) && return side < 0 ? 1.0 : 0.0
    λ, χ, ψ = float64params(d)
    t₀ = log(Float64(x))
    # The density of T = log(X) is log-concave, with its mode where λ - (ψeᵗ - χe⁻ᵗ)/2 = 0
    s = hypot(λ, concentration(χ, ψ))
    tmode = λ ≥ 0 ? log(λ + s) - log(ψ) : log(χ) - log(s - λ)
    if side * (t₀ - tmode) < 0
        return 1 - integratetail(λ, χ, ψ, t₀, -side)
    else
        return integratetail(λ, χ, ψ, t₀, side)
    end
end

# Integrate the density of T = log(X) from t₀, on the given side of the mode, and outwards
function integratetail(λ, χ, ψ, t₀, side)
    logconst = -log(2) - logbesselkx(λ, concentration(χ, ψ)) - λ * (log(χ) - log(ψ)) / 2
    left, right = exp(log(χ) - t₀) / 2, exp(log(ψ) + t₀) / 2
    f₀ = logconst + λ * t₀ - (sqrt(left) - sqrt(right))^2
    isfinite(f₀) || return 0.0
    # The log density at t₀ + side δ, relative to t₀, is -drop(δ). Find an end point where the drop is
    # between 40 and 50. The density is decreasing and log-concave, so the rest is negligible
    drop(δ) = left * expm1(-side * δ) + right * expm1(side * δ) - λ * side * δ
    lower, upper = 0.0, 1.0
    while drop(upper) < 40
        lower, upper = upper, 2upper
    end
    while drop(upper) > 50 && upper - lower > eps(upper)
        middle = (lower + upper) / 2
        drop(middle) < 40 ? (lower = middle) : (upper = middle)
    end
    integral, _ = quadgk(δ -> exp(-drop(δ)), 0.0, upper; rtol=1e-11, maxevals=10^5)
    return min(exp(f₀) * integral, 1.0)
end
