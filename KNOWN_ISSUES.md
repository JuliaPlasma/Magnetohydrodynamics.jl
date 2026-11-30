# Known issues

### K1 · `Project.toml` pins unregistered `GeometricSolvers` via `[sources]`, which blocks General registration

- **location:** `Project.toml:32`
- **evidence:** `Project.toml` declares
  `GeometricSolvers = {url = "https://github.com/JuliaGNI/GeometricSolvers.jl", rev = "c8317f85b088d945aed129b4c5b933516350d8b3"}`
  in `[sources]`, because `GeometricSolvers` is not yet registered in the General registry. Remove
  this `[sources]` entry once `GeometricSolvers` is registered.
- **kind:** upstream
- **found:** 2026-11-30
