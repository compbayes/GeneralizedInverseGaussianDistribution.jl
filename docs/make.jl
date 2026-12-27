using Documenter, GeneralizedInverseGaussianDistribution

DocMeta.setdocmeta!(GeneralizedInverseGaussianDistribution, :DocTestSetup,
    :(using GeneralizedInverseGaussianDistribution); recursive=true)

makedocs(;
    sitename="GeneralizedInverseGaussianDistribution.jl",
    modules=[GeneralizedInverseGaussianDistribution],
    authors="Mattias Villani",
    checkdocs=:exports,
    remotes=Dict(dirname(@__DIR__) =>
        (Documenter.Remotes.GitHub("compbayes", "GeneralizedInverseGaussianDistribution.jl"), "main")),
    format=Documenter.HTML(;
        prettyurls=get(ENV, "CI", "false") == "true",
        canonical="https://compbayes.github.io/GeneralizedInverseGaussianDistribution.jl",
        edit_link="main",
    ),
    pages=[
        "Home" => "index.md",
        "The distribution" => "distribution.md",
        "Sampling" => "sampling.md",
        "API" => "api.md",
    ],
)

deploydocs(; repo="github.com/compbayes/GeneralizedInverseGaussianDistribution.jl.git", devbranch="main")
