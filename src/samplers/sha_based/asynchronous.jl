const SHAsync = SuccessiveHalving{false}

"""
    ASHA(; R, η=3, r_min=1, budget=nothing, inner=RandomSampler())

Asynchronous successive halving (Li et al., 2020, https://doi.org/10.48550/arXiv.1810.05934):
one bracket with rungs at resource levels `r_min`, `η r_min`, … up to `R`, which grows for as
long as the search runs. Each new trial promotes the best trial that has not been promoted yet
among the top `1/η` completed in its rung, trying the highest rung first; if there is none,
`inner` draws a new configuration at `r_min`. The search stops after the `n` trials given to
`Hyperoptimizer`, or once the trials' resource levels add up to `budget`.
"""
const ASHA = SuccessiveHalving{false,<:Union{RandomSampler,SobolSampler}}

SuccessiveHalving{false,<:Union{RandomSampler,SobolSampler}}(; R::Int, η::Int=3, r_min::Int=1, budget::Union{Int,Nothing}=nothing,
                                                            inner::Union{RandomSampler,SobolSampler}=RandomSampler()) =
    SuccessiveHalving{false}(; R=R, η=η, r_min=r_min, budget=budget, inner=inner)

function _make_bracket(s::SHAsync, iteration::Int, bracket::Int)
    rungs = [ActiveRung(rung, typemax(Int), _resource(s.R, s.r_min, s.η, bracket, rung), Int[])
             for rung in 1:_n_rungs(s.R, s.r_min, s.η, bracket)]
    return ActiveBracket(iteration, bracket, rungs)
end

function _bracket_decision(s::SHAsync, bracket::ActiveBracket, runs)
    n_rungs = length(bracket.rungs)
    for rung in (n_rungs-1):-1:1
        promoted = _promoted_ids(runs, bracket.rungs[rung+1])
        told = _told_sorted(runs, bracket.rungs[rung])
        top = first(told, length(told) ÷ s.η)
        idx = findfirst(t -> first(t) ∉ promoted, top)
        idx === nothing || return _promote(bracket, bracket.rungs[rung], first(top[idx]))
    end
    return _draw(bracket, bracket.rungs[1])
end

on_tell!(::SHAsync, runs, entry) = nothing
exhausted(s::SHAsync, ho) = s.budget !== nothing && sum(e -> e.params.r, ho.runs; init=0) >= s.budget
