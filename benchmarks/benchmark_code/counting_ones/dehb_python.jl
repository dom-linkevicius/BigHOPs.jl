using JLD2
using Random
using StableRNGs: StableRNG

include(joinpath(@__DIR__, "counting_ones.jl"))

const IMPL = ARGS[1]
const NCAT = parse(Int, ARGS[2])
const NCONT = parse(Int, ARGS[3])
const REPEATS = parse(Int, ARGS[4]):parse(Int, ARGS[5])
const D = NCAT + NCONT
const TARGET = 1e4
const MIN_BUDGET = 576 / D
const MAX_BUDGET = 93312 ÷ D
const SMAX = floor(Int, log(ETA, MAX_BUDGET / MIN_BUDGET))
const LOWEST_RUNG = MAX_BUDGET ÷ ETA^SMAX
const KEYS = keys(counting_ones_candidates(NCAT, NCONT))
const RESULTS = joinpath(@__DIR__, "..", "..", "results", "dehb_comparison", "counting_ones_$(NCAT)cat_$(NCONT)cont_$(IMPL)")

if IMPL == "automl"
    using PythonCall
end

function iteration_budget()
    return sum(BigHOPs._capacity(MAX_BUDGET, LOWEST_RUNG, ETA, bracket, rung) * BigHOPs._resource(MAX_BUDGET, LOWEST_RUNG, ETA, bracket, rung)
               for bracket in 1:(SMAX+1) for rung in 1:BigHOPs._n_rungs(MAX_BUDGET, LOWEST_RUNG, ETA, bracket))
end
const ITERATIONS = ceil(Int, TARGET * MAX_BUDGET / iteration_budget())

ours_objective(p) = noisy_f(p, p.r, NCAT, NCONT)

function run_ours(repeat)
    ho = Hyperoptimizer(ours_objective, counting_ones_candidates(NCAT, NCONT),
                        DEHB(R=MAX_BUDGET, η=ETA, r_min=LOWEST_RUNG, iterations=ITERATIONS, rng=StableRNG(repeat)))
    run!(ho; executor=Serial())
    return _trials(ho, D)
end

configuration_space(seed) =
    pyimport("ConfigSpace").ConfigurationSpace(seed=seed, space=pydict(Dict(String(key) => startswith(String(key), "cat") ? pylist([0, 1]) : pytuple((0.0, 1.0))
                                                                           for key in KEYS)))

function evaluate!(trials, config, fidelity, repeat, start)
    b = round(Int, pyconvert(Float64, fidelity))
    p = NamedTuple{KEYS}(Tuple(pyconvert(Float64, config[String(key)]) for key in KEYS))
    value = noisy_f(p, b, NCAT, NCONT)
    push!(trials.r, b)
    push!(trials.value, value)
    push!(trials.true_regret, true_regret(p, D))
    if length(trials.r) % 10_000 == 0
        println("$(IMPL) $(NCAT)+$(NCONT) repeat=$repeat  progress  $(round(time() - start; digits=1))s  trials=$(length(trials.r))")
        flush(stdout)
    end
    return pydict(Dict("fitness" => value, "cost" => b))
end

function run_theirs(repeat)
    trials = (r=UInt16[], value=Float32[], true_regret=Float32[])
    start = time()
    f = pyfunc((config; fidelity) -> evaluate!(trials, config, fidelity, repeat, start))
    dehb = pyimport("dehb").DEHB(cs=configuration_space(repeat), f=f, min_fidelity=MIN_BUDGET, max_fidelity=MAX_BUDGET, eta=ETA,
                                 n_workers=1, seed=repeat, save_freq="end", output_path=mktempdir(), log_level="ERROR")
    dehb.run(brackets=(SMAX + 1) * ITERATIONS)
    return trials
end

mkpath(RESULTS)
for repeat in REPEATS
    path = joinpath(RESULTS, "repeat_$repeat.jld2")
    isfile(path) && continue
    Random.seed!(repeat)
    elapsed = @elapsed trials = IMPL == "automl" ? run_theirs(repeat) : run_ours(repeat)
    JLD2.jldsave(path * ".tmp"; ncat=NCAT, ncont=NCONT, target=TARGET, r_max=MAX_BUDGET, trials)
    mv(path * ".tmp", path; force=true)
    println("$(IMPL) $(NCAT)+$(NCONT) repeat=$repeat  $(round(elapsed; digits=1))s  trials=$(length(trials.r))  " *
            "budget/b_max=$(round(sum(Float64, trials.r) / MAX_BUDGET; digits=1))  " *
            "best true regret=$(round(minimum(trials.true_regret); digits=5))")
    flush(stdout)
end
