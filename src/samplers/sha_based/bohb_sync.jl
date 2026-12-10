struct BOHBKDE
    x::Matrix{Float64}
    h_x::Vector{Float64}
    k::Matrix{Int}
    h_k::Vector{Float64}
end

struct BOHBModel
    r::Int
    gaussian::Vector{Int}
    nominal::Vector{Int}
    levels::Vector{Int}
    good::BOHBKDE
    bad::BOHBKDE
end

"""
    BOHBSampler(; ρ=1/3, q=0.15, N_s=64, N_min=nothing, b_w=3, min_bandwidth=1e-3,
                rng=StableRNG(1))

The kernel-density sampler inside `BOHB`; construct `BOHB` rather than using this directly.
"""
struct BOHBSampler{T<:Random.AbstractRNG} <: Sampler
    ρ::Float64
    q::Float64
    N_s::Int
    N_min::Union{Nothing,Int}
    b_w::Float64
    min_bandwidth::Float64
    rng::T
    observations::Dict{Int,Vector{Int}}
    model::Base.RefValue{Union{Nothing,BOHBModel}}
    stale::Base.RefValue{Bool}
end
function BOHBSampler(; ρ::Real=1 / 3, q::Real=0.15, N_s::Int=64, N_min::Union{Nothing,Int}=nothing, b_w::Real=3,
                     min_bandwidth::Real=1e-3, rng::Random.AbstractRNG=StableRNG(1))
    0 <= ρ <= 1 || throw(ArgumentError("ρ must be in [0, 1], got $ρ"))
    0 < q < 1 || throw(ArgumentError("q must be in (0, 1), got $q"))
    N_s > 0 || throw(ArgumentError("N_s must be positive, got $N_s"))
    N_min === nothing || N_min > 0 || throw(ArgumentError("N_min must be positive, got $N_min"))
    b_w > 0 || throw(ArgumentError("b_w must be positive, got $b_w"))
    min_bandwidth > 0 || throw(ArgumentError("min_bandwidth must be positive, got $min_bandwidth"))
    return BOHBSampler(Float64(ρ), Float64(q), N_s, N_min, Float64(b_w), Float64(min_bandwidth), rng,
                       Dict{Int,Vector{Int}}(), Ref{Union{Nothing,BOHBModel}}(nothing), Ref(false))
end

init(s::BOHBSampler, candidates, n) = s

_bohb_standalone() = throw(ArgumentError("BOHBSampler can't be used on its own; construct BOHB(; R, ...) instead"))
on_tell!(::BOHBSampler, runs, entry) = _bohb_standalone()
exhausted(::BOHBSampler, ho) = _bohb_standalone()
blocked(::BOHBSampler, ho) = _bohb_standalone()
create_run_entry(::BOHBSampler, ho, id, params, unit_params) = _bohb_standalone()
(::BOHBSampler)(candidates, runs) = _bohb_standalone()

"""
    BOHB(; R, η=3, r_min=1, iterations=1, ρ=1/3, q=0.15, N_s=64, N_min=nothing, b_w=3,
         min_bandwidth=1e-3, rng=StableRNG(1))

`Hyperband`'s schedule with the first rung of each bracket drawn from kernel density
estimates, following the paper (Falkner et al., 2018, https://arxiv.org/abs/1807.01774),
with the details it leaves open taken from the reference implementation
(https://github.com/automl/HpBandSter). Promotions are as in `Hyperband`.

A fraction `ρ` of draws, and every draw before a resource level has enough completed
trials, is uniform at random. Otherwise the `N` completed trials at the largest such level
are split into the best `max(N_min, ⌊qN⌋)` and the rest, and the draw is whichever of `N_s`
samples from the good density, with bandwidths widened by `b_w` except on `Nominal`, has
the highest ratio of good to bad density. `N_min` defaults to the number of hyperparameters
plus one, and anything lower throws an `ArgumentError`.
"""
const BOHB = SuccessiveHalving{:hyperband,<:BOHBSampler}

SuccessiveHalving{:hyperband,<:BOHBSampler}(; R::Int, η::Int=3, r_min::Int=1, iterations::Int=1, ρ::Real=1 / 3,
                                             q::Real=0.15, N_s::Int=64, N_min::Union{Nothing,Int}=nothing, b_w::Real=3,
                                             min_bandwidth::Real=1e-3, rng::Random.AbstractRNG=StableRNG(1)) =
    SuccessiveHalving{:hyperband}(;R=R, η=η, r_min=r_min, iterations=iterations,
                            inner=BOHBSampler(; ρ=ρ, q=q, N_s=N_s, N_min=N_min, b_w=b_w,
                                              min_bandwidth=min_bandwidth, rng=rng))

function _init_inner(inner::BOHBSampler, ::SuccessiveHalving, candidates)
    d = length(candidates)
    N_min = something(inner.N_min, d + 1)
    # Paper leaves N_min free (d + 1 in its experiments); HpBandSter requires at least d + 1.
    N_min > d || throw(ArgumentError("N_min must be at least the number of hyperparameters plus one ($(d + 1)), got $N_min"))
    return BOHBSampler(inner.ρ, inner.q, inner.N_s, N_min, inner.b_w, inner.min_bandwidth, inner.rng,
                       Dict{Int,Vector{Int}}(), Ref{Union{Nothing,BOHBModel}}(nothing), Ref(false))
end

function _tell_inner!(b::BOHBSampler, s, runs, entry)
    entry.status === Completed || return nothing
    r = entry.params.r
    push!(get!(b.observations, r, Int[]), entry.id)
    if b.model[] === nothing || r >= b.model[].r
        b.stale[] = true
    end
    return nothing
end

# Paper fits from N_min + 2 trials; HpBandSter needs more than d in each set.
_fittable(N_min::Int, q::Real, d::Int, N::Int) = N - max(N_min, floor(Int, q * N)) > d
_fittable(b::BOHBSampler, d::Int) = any(ids -> _fittable(b.N_min, b.q, d, length(ids)), values(b.observations))

_scott(row, d) = 1.06 * std(row; corrected=false) * length(row)^(-1 / (4 + d))

function _bohb_kde(b::BOHBSampler, u, gaussian, nominal, levels)
    d = size(u, 1)
    x = u[gaussian, :]
    k = clamp.(ceil.(Int, u[nominal, :] .* levels), 1, levels)
    # Paper: plain Scott's rule. Floor from HpBandSter for constant columns, cap from statsmodels' AA bound.
    h_x = [max(_scott(row, d), b.min_bandwidth) for row in eachrow(x)]
    h_k = [max(min(_scott(row, d), (c - 1) / c), b.min_bandwidth) for (row, c) in zip(eachrow(k), levels)]
    return BOHBKDE(x, h_x, k, h_k)
end

function _bohb_model(b::BOHBSampler, candidates, runs)
    # Paper names only continuous and categorical; Ordinal is Gaussian, as integers are in HpBandSter.
    nominal = [j for (j, c) in enumerate(candidates) if c isa Nominal]
    gaussian = setdiff(1:length(candidates), nominal)
    levels = [length(c) for c in candidates if c isa Nominal]
    r = maximum(r for (r, ids) in b.observations if _fittable(b.N_min, b.q, length(candidates), length(ids)))
    ranked = sort(b.observations[r]; by=id -> runs[id].value)
    n_good = max(b.N_min, floor(Int, b.q * length(ranked)))
    # Paper's good and worst sets overlap for small N; as in HpBandSter, bad is the disjoint rest.
    good = stack(getfield.(runs[ranked[1:n_good]], :unit_params))
    bad = stack(getfield.(runs[ranked[(n_good+1):end]], :unit_params))
    return BOHBModel(r, gaussian, nominal, levels,
                     _bohb_kde(b, good, gaussian, nominal, levels), _bohb_kde(b, bad, gaussian, nominal, levels))
end

function _density(kde::BOHBKDE, levels, x, k)
    total = 0.0
    for i in axes(kde.x, 2)
        p = 1.0
        for j in eachindex(x)
            p *= pdf(Normal(kde.x[j, i], kde.h_x[j]), x[j])
        end
        for j in eachindex(k)
            # Declared levels, not statsmodels' levels in the data, which divides by zero at one level.
            p *= k[j] == kde.k[j, i] ? 1 - kde.h_k[j] : kde.h_k[j] / (levels[j] - 1)
        end
        total += p
    end
    return total / size(kde.x, 2)
end

function _sample_l_prime(b::BOHBSampler, kde::BOHBKDE, levels)
    i = rand(b.rng, axes(kde.x, 2))
    # Paper's l′ is untruncated; HpBandSter truncates to [0, 1], the encoded range.
    x = [rand(b.rng, truncated(Normal(kde.x[j, i], b.b_w * kde.h_x[j]), 0.0, 1.0)) for j in axes(kde.x, 1)]
    # Paper widens every bandwidth by b_w; HpBandSter doesn't on Nominal and redraws over all levels.
    k = [rand(b.rng) < (1 - kde.h_k[j]) ? kde.k[j, i] : rand(b.rng, 1:c) for (j, c) in enumerate(levels)]
    return x, k
end

function _get_model!(b::BOHBSampler, candidates, runs)
    b.stale[] || return b.model[]
    b.model[] = _bohb_model(b, candidates, runs)
    b.stale[] = false
    return b.model[]
end

function _sample_sh_inner(s::BOHB, candidates, runs, ::SHDecision{:draw})
    b = s.inner
    rand(b.rng) < b.ρ && return rand(b.rng, length(candidates))
    _fittable(b, length(candidates)) || return rand(b.rng, length(candidates))
    model = _get_model!(b, candidates, runs)
    samples = [_sample_l_prime(b, model.good, model.levels) for _ in 1:b.N_s]
    # Paper takes l/g directly; HpBandSter floors both at 1e-32 to avoid dividing by zero.
    scores = [max(1e-32, _density(model.bad, model.levels, x, k)) / max(_density(model.good, model.levels, x, k), 1e-32)
              for (x, k) in samples]
    x, k = samples[argmin(scores)]
    u = zeros(length(candidates))
    u[model.gaussian] = x
    u[model.nominal] = (k .- 0.5) ./ model.levels
    return u
end
