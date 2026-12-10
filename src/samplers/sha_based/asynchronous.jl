"""
    ASHA(; R, η=3, r_min=1, budget=nothing, inner=RandomSampler())

Asynchronous successive halving (Li et al., 2020, https://doi.org/10.48550/arXiv.1810.05934):
one bracket with rungs at resource levels `r_min`, `η r_min`, … up to `R`, which grows for as
long as the search runs. Each new trial promotes the best trial that has not been promoted yet
among the top `1/η` completed in its rung, trying the highest rung first; if there is none,
`inner` draws a new configuration at `r_min`. The search stops after the `n` trials given to
`Hyperoptimizer`, or once the trials' resource levels add up to `budget`.
"""
struct ASHA{S<:Union{RandomSampler,SobolSampler}} <: Sampler
    R::Int
    r_min::Int
    η::Int
    budget::Union{Int,Nothing}
    inner::S
    rungs::Vector{ActiveRung}
end

_asha_rungs(R::Int, r_min::Int, η::Int) =
    [ActiveRung(rung, typemax(Int), _resource(R, r_min, η, 1, rung), Int[]) for rung in 1:(_smax(R, r_min, η)+1)]

function ASHA(; R::Int, η::Int=3, r_min::Int=1, budget::Union{Int,Nothing}=nothing,
              inner::Union{RandomSampler,SobolSampler}=RandomSampler())
    R > 0 || throw(ArgumentError("R must be positive, got $R"))
    η > 1 || throw(ArgumentError("η must be greater than 1, got $η"))
    r_min > 0 || throw(ArgumentError("r_min must be positive, got $r_min"))
    r_min <= R || throw(ArgumentError("r_min must be <= R, got r_min=$r_min, R=$R"))
    budget === nothing || budget > 0 || throw(ArgumentError("budget must be positive, got $budget"))
    r_top = r_min * η^_smax(R, r_min, η)
    r_top == R || @warn "ASHA: the top resource level reached is $r_top, short of the requested R=$R -- the rungs only land exactly on R when R/r_min is an exact power of η"
    return ASHA(R, r_min, η, budget, inner, _asha_rungs(R, r_min, η))
end

function _get_job(s::ASHA, runs)
    for rung in (length(s.rungs)-1):-1:1
        promoted = _promoted_ids(runs, s.rungs[rung+1])
        told = _told_sorted(runs, s.rungs[rung])
        promotable = [id for (id, _) in first(told, length(told) ÷ s.η) if id ∉ promoted]
        isempty(promotable) || return rung + 1, first(promotable)
    end
    return 1, nothing
end

function (s::ASHA)(candidates, runs)
    _, promoted_from = _get_job(s, runs)
    promoted_from === nothing && return s.inner(candidates, runs)
    return copy(runs[promoted_from].unit_params)
end

function create_run_entry(s::ASHA, ho, id, params, unit_params)
    rung, promoted_from = _get_job(s, ho.runs)
    push!(s.rungs[rung].ids, id)
    params = _add_r(params, s.rungs[rung].resource)
    promoted_from === nothing && return RunEntry(id, params, unit_params, Dict{Symbol,Any}(:rung => rung))
    metadata = Dict{Symbol,Any}(:rung => rung, :promoted_from => promoted_from)
    return RunEntry(id, params, unit_params, metadata; pre_artefact=ho.runs[promoted_from].post_artefact)
end

on_tell!(::ASHA, runs, entry) = nothing
init(s::ASHA, candidates, n) =
    ASHA(s.R, s.r_min, s.η, s.budget, init(s.inner, candidates, n), _asha_rungs(s.R, s.r_min, s.η))
exhausted(s::ASHA, ho) = s.budget !== nothing && sum(e -> e.params.r, ho.runs; init=0) >= s.budget
blocked(::ASHA, ho) = false
