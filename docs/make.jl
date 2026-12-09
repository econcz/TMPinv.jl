using Documenter
using TMPinv

makedocs(;
    sitename = "TMPinv.jl",
    authors = "Ilya Bolotov",
    modules = [TMPinv],
    repo = Remotes.GitHub("econcz", "TMPinv.jl"),
    format = Documenter.HTML(;
        prettyurls = get(ENV, "CI", "false") == "true",
        canonical = "https://econcz.github.io/TMPinv.jl",
        edit_link = "main",
        size_threshold = 400 * 2^10,
    ),
    pages = [
        "Home" => "index.md",
        "How TMPinv Works" => "method.md",
        "Examples" => "examples.md",
        "User Reference" => "reference.md",
        "Troubleshooting and Limitations" => "troubleshooting.md",
        "Differences and Changes" => "versions.md",
        "Citing and License" => "citing.md",
        "API" => "api.md",
    ],
    checkdocs = :exports,
)

deploydocs(;
    repo = "github.com/econcz/TMPinv.jl",
    devbranch = "main",
)
