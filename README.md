# Magnetohydrodynamics

Structure-preserving magnetohydrodynamics models and solvers in Julia.

**Status.** Pre-1.0 local development scaffold. See [CHANGELOG.md](CHANGELOG.md) for changes and
[KNOWN_ISSUES.md](KNOWN_ISSUES.md) for current limitations.

## Development

Run the test suite from the repository root:

```sh
julia --startup-file=no --project=. -e 'using Pkg; Pkg.test()'
```

Format modified Julia files according to `.JuliaFormatter.toml` (`style = "sciml"`), and enable
the shared git hooks once installed into `.githooks`:

```sh
git config core.hooksPath .githooks
```
