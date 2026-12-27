using GeneralizedInverseGaussianDistribution, Test
using GeneralizedInverseGaussianDistribution: logbesselkx, besselkratio, besselkratio_increment

# Reference values: log(exp(x) K_ν(x)) in BigFloat, from the integral of exp(-x cosh(t)) cosh(νt) over
# t > 0. The trapezoidal rule converges faster than exponentially for this integrand.
function biglogbesselkx(ν, x; h=1 / 32)
    ν, x = abs(big(ν)), big(x)
    logf(t) = ν * t - x * (cosh(t) - 1) + log1p(exp(-2ν * t)) - log(big(2))
    h = big(h) / max(1, sqrt(sqrt(ν^2 + x^2)) / 4)
    tmax = asinh(ν / x)
    logfmax = logf(tmax)
    total = exp(logf(big(0)) - logfmax) / 2
    t = h
    while t < tmax || logf(t) > logfmax - 90
        total += exp(logf(t) - logfmax)
        t += h
    end
    return logfmax + log(total * h)
end

NU = [0, 0.3, 0.5, 0.95, 1, 5, 19.9, 20, 50, 250, 1000]
X = [1e-100, 1e-8, 1e-3, 0.1, 1, 10, 1e3, 0.99e5, 1.01e5, 0.99e7, 1.01e7]

setprecision(BigFloat, 160) do
    # The reference is itself right: closed form for ν = 1/2, and unchanged with a smaller step
    @test biglogbesselkx(0.5, 1.7) ≈ log(big(π) / 2 / big(1.7)) / 2 rtol = 1e-30
    @test biglogbesselkx(7.3, 0.2) ≈ biglogbesselkx(7.3, 0.2; h=1 / 64) rtol = 1e-30

    @testset "logbesselkx, ν = $ν" for ν in NU
        for x in X
            reference = biglogbesselkx(ν, x)
            @test logbesselkx(ν, x) ≈ reference rtol = 1e-14 atol = 2e-14
            @test logbesselkx(-ν, x) == logbesselkx(ν, x)
        end
    end

    @testset "besselkratio, ν = $ν" for ν in [-1; -0.7; -0.2; NU]
        for x in X
            q = x * exp(biglogbesselkx(ν + 1, x) - biglogbesselkx(ν, x))
            @test besselkratio(Float64(ν), x) ≈ q rtol = 1e-13
            qnext = x * exp(biglogbesselkx(ν + 2, x) - biglogbesselkx(ν + 1, x))
            # The difference loses some digits, at most as many as in s = √(ν² + x²) < 1e5
            @test besselkratio_increment(Float64(ν), x) ≈ q * (qnext - q) rtol = 1e-9
        end
    end
end

# No overflow or underflow at the ends of the range of Float64
for ν in (0.0, 0.5, 1.0, 5.0, 30.0, 1e6, 1e10), x in (1e-300, 1e-150, 1.0, 1e150, 1e300)
    @test isfinite(logbesselkx(ν, x))
    @test isfinite(besselkratio(ν, x))
end
