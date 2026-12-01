# Known issues

### K1 · `Project.toml` pins unregistered `GeometricSolvers` via `[sources]`, which blocks General registration

- **location:** `Project.toml:32`
- **evidence:** `Project.toml` declares
  `GeometricSolvers = {url = "https://github.com/JuliaGNI/GeometricSolvers.jl", rev = "c8317f85b088d945aed129b4c5b933516350d8b3"}`
  in `[sources]`, because `GeometricSolvers` is not yet registered in the General registry. Remove
  this `[sources]` entry once `GeometricSolvers` is registered.
- **kind:** upstream
- **found:** 2026-11-30

### K2 · `FieldSpace` weight callable probe evaluates `(x0, y0)` twice and rewrites inner `MethodError`s to `ArgumentError`

- **location:** `src/fields/field_space.jl:118-123`
- **evidence:** `_build_weighted_matrix` calls `f(x0, y0)` inside a `try`/`catch` block before
  `_fill_weighted!` loops over `(xs, ys)`, evaluating the first quadrature node `(x0, y0)` twice
  and catching any `MethodError` thrown inside a 2-argument `weight(x, y)` at `(x0, y0)` to
  rethrow it as `ArgumentError("FieldSpace: weight callable ... could not be evaluated at a 2D point")`.
- **kind:** defect
- **found:** 2026-12-01
