# Allocation-measurement barrier: one warm-up call followed by the minimum of `n`
# warm `@allocated` readings, filtering out occasional process-wide runtime spikes.
@noinline function min_allocated(n::Int, f::F, args...; kw...) where {F}
    n >= 1 || throw(ArgumentError("min_allocated requires n >= 1, got $n"))
    f(args...; kw...)
    bytes = typemax(Int)
    for _ in 1:n
        bytes = min(bytes, @allocated f(args...; kw...))
    end
    return bytes
end

min_allocated(f::F, args...; kw...) where {F} = min_allocated(5, f, args...; kw...)
