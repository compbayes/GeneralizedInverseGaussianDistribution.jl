# Modified Bessel functions of the second kind on the log scale, and their ratios. All in Float64.

const DEBYE_MINORDER = 20.0   # with 12 terms, the expansion is accurate to rounding from here

# Coefficients (of p⁰, p¹, ...) of the polynomials U₀, ..., Uₙ in the Debye expansion, from the
# recurrence Uₖ₊₁(p) = p²(1 - p²)Uₖ'(p)/2 + ∫₀ᵖ (1 - 5t²)Uₖ(t)dt / 8 (DLMF 10.41.9)
function debye_polynomials(n)
    U = [[big(1) // 1]]
    for _ in 1:n
        next = zeros(Rational{BigInt}, length(U[end]) + 3)
        for (i, c) in enumerate(U[end])
            j = i - 1 # the term c pʲ
            next[j+2] += c * (j // 2 + 1 // (8 * (j + 1)))
            next[j+4] -= c * (j // 2 + 5 // (8 * (j + 3)))
        end
        push!(U, next)
    end
    return U
end

# Uₖ(p) is pᵏ times a polynomial of degree k in p². Element k + 1 has its coefficients, padded with zeros
const DEBYE = let n = 12
    U = debye_polynomials(n)
    ntuple(i -> ntuple(j -> j ≤ i ? Float64(U[i][i+2(j-1)]) : 0.0, n + 1), n + 1)
end

"""
    logbesselkx(ν, x)

Logarithm of the scaled modified Bessel function of the second kind, `log(exp(x) * K_ν(x))`, for
real `ν` and `x > 0`, without overflow or underflow for large `|ν|` or for small or large `x`.
"""
logbesselkx(ν::Real, x::Real) = logbesselkx(Float64(ν), Float64(x))
function logbesselkx(ν::Float64, x::Float64)
    ν = abs(ν)
    if ν ≥ DEBYE_MINORDER
        return logbesselkx_debye(ν, x)
    elseif x > 1e7
        # Large x (DLMF 10.40.2), where besselkx fails from about 1e9. The next term is of relative order
        # (ν²/2x)³ < 1e-14
        a₁ = (4ν^2 - 1) / 8x
        a₂ = a₁ * (4ν^2 - 9) / 16x
        return log(π / 2) / 2 - log(x) / 2 + log1p(a₁ + a₂)
    elseif ν * (log(2) - log(x)) > 600
        # K_ν(x) ≈ Γ(ν)(2/x)^ν/2, which may overflow. Here ν > 0.8 and x < 1e-12, so the relative
        # error is negligible
        return loggamma(ν) - log(2) + ν * (log(2) - log(x))
    else
        return log(besselkx(ν, x))
    end
end

# Uniform asymptotic expansion for large ν (DLMF 10.41.4)
function logbesselkx_debye(ν, x)
    s = hypot(ν, x)
    p = ν / s
    # The sum of (-1)ᵏ Uₖ(p)/νᵏ, where p/ν = 1/s
    series = evalpoly(-1 / s, map(coefficients -> evalpoly(p^2, coefficients), DEBYE))
    ratio = ν / x
    logratio = isfinite(ratio) ? asinh(ratio) : log(2) + log(ν) - log(x)
    # The exponent is x - s + ν asinh(ν/x), with x - s written without cancellation
    return (log(π / 2) - log(s)) / 2 + log(series) + ν * logratio - ν * (ν / (s + x))
end

"""
    besselkratio(ν, x)

The scaled ratio `x * K_{ν+1}(x) / K_ν(x)` for `ν ≥ -1` and `x > 0`. The factor `x` keeps it finite
as `x → 0`, where it tends to `2ν` for `ν > 0`.
"""
function besselkratio(ν::Float64, x::Float64)
    # Forward recurrence q_ν = 2ν + x²/q_{ν-1}, which is stable. For large ν it starts 30 steps down.
    nsteps = ν ≥ DEBYE_MINORDER + 31 ? 30 : max(floor(Int, ν), 0)
    μ = ν - nsteps
    q = exp(log(x) + logbesselkx(μ + 1, x) - logbesselkx(μ, x))
    for _ in 1:nsteps
        μ += 1
        q = 2μ + x * (x / q)
    end
    return q
end

"""
    besselkratio_increment(ν, x)

`q_ν (q_{ν+1} - q_ν)` for `ν ≥ -1`, where `q_ν` is [`besselkratio`](@ref). This is ψ² times the variance
of GIG(ν, χ, ψ) with `x = √(χψ)`.
"""
function besselkratio_increment(ν::Float64, x::Float64)
    s = hypot(ν, x)
    if s > 1e5
        # The difference cancels for large s. Expansion of the Riccati equation x q' = q² - 2νq - x²
        # in 1/s, with relative error of order 1/s²
        return s * (1 + ν / s)^2 + (x / s)^4
    end
    q = besselkratio(ν, x)
    qnext = ν < 0 ? besselkratio(ν + 1, x) : 2(ν + 1) + x * (x / q)
    return q * (qnext - q)
end
