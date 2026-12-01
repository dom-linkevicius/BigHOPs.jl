using BigHOPs
using PythonCall
using StableRNGs: StableRNG

include(joinpath(@__DIR__, "..", "virtual_benchmark.jl"))

const MODEL = "nn"
const TASK_ID = 31
const R_MIN = 3
const R_MAX = 243
const ETA = 3
const WORKERS = 40

const BENCH = pyimport("hpobench.benchmarks.ml.tabular_benchmark").TabularBenchmark(
    model=MODEL, task_id=TASK_ID, data_dir=joinpath(@__DIR__, "..", "..", "data", "hpobench"))

const CANDIDATES = NamedTuple(Symbol(pyconvert(String, hp.name)) => Ordinal(pyconvert(Vector{Float64}, hp.sequence))
                              for hp in BENCH.get_configuration_space(seed=1).get_hyperparameters())

function hpobench_objective(p; pre_artefact=nothing)
    configuration = pydict(Dict(String(name) => p[name] for name in keys(CANDIDATES)))
    fidelity = pydict(Dict("iter" => get(p, :r, R_MAX), "subsample" => 1))
    result = BENCH.objective_function(configuration=configuration, fidelity=fidelity)
    runs = collect(result["info"].values())
    training_time = sum(pyconvert(Float64, run["model_cost"]) + pyconvert(Float64, run["val_costs"]["acc"]) for run in runs)
    test_loss = sum(1 - pyconvert(Float64, run["test_scores"]["acc"]) for run in runs) / length(runs)
    return pyconvert(Float64, result["function_value"]), (; training_time, test_loss)
end

const OBJECTIVE = Stateful(hpobench_objective)

function _iteration_budget()
    smax = BigHOPs._smax(R_MAX, R_MIN, ETA)
    return sum(BigHOPs._capacity(R_MAX, R_MIN, ETA, bracket, rung) * BigHOPs._resource(R_MAX, R_MIN, ETA, bracket, rung)
               for bracket in 1:(smax+1) for rung in 1:BigHOPs._n_rungs(R_MAX, R_MIN, ETA, bracket))
end
const ITERATION_BUDGET = _iteration_budget()
_iterations(target) = max(1, ceil(Int, target / (ITERATION_BUDGET / R_MAX)))

function _make(name::String, target::Float64, seed::Int)
    name == "Random" &&
        return Hyperoptimizer(OBJECTIVE, CANDIDATES; sampler=RandomSampler(StableRNG(seed)), n=round(Int, target))
    name == "Hyperband" &&
        return Hyperoptimizer(OBJECTIVE, CANDIDATES,
                              Hyperband(R=R_MAX, η=ETA, r_min=R_MIN, iterations=_iterations(target),
                                        inner=RandomSampler(StableRNG(seed))))
    name == "ASHA" &&
        return Hyperoptimizer(OBJECTIVE, CANDIDATES,
                              ASHA(R=R_MAX, η=ETA, r_min=R_MIN, iterations=_iterations(target),
                                   inner=RandomSampler(StableRNG(seed))))
    name == "BOHB" &&
        return Hyperoptimizer(OBJECTIVE, CANDIDATES,
                              BOHB(R=R_MAX, η=ETA, r_min=R_MIN, iterations=_iterations(target), rng=StableRNG(seed)))
    return Hyperoptimizer(OBJECTIVE, CANDIDATES,
                          DEHB(R=R_MAX, η=ETA, r_min=R_MIN, iterations=_iterations(target), rng=StableRNG(seed)))
end

_seconds(executor, t) = (t - executor.origin).value / 1000

function _trials(ho, executor)
    told = filter(e -> e.status == BigHOPs.Completed, ho.runs)
    return (r=UInt16[get(e.params, :r, R_MAX) for e in told], value=Float64[e.value for e in told],
            test_loss=Float64[e.post_artefact.test_loss for e in told],
            start=Float64[_seconds(executor, e.metadata[:start_time]) for e in told],
            finish=Float64[_seconds(executor, e.metadata[:end_time]) for e in told])
end

function run_task(task)
    (; sampler, target, repeat) = task
    ho = _make(sampler, target, repeat)
    executor = VirtualBenchmarkExecutor(WORKERS)
    elapsed = @elapsed run!(ho; executor)
    trials = _trials(ho, executor)
    println("$sampler repeat=$repeat  $(round(elapsed; digits=1))s  trials=$(length(trials.r))  " *
            "virtual=$(round(maximum(trials.finish) / 3600; digits=1))h  best val loss=$(round(minimum(trials.value); digits=5))")
    flush(stdout)
    global_min = (val=pyconvert(Float64, BENCH.global_minimums["val"]["acc"]),
                  test=pyconvert(Float64, BENCH.global_minimums["test"]["acc"]))
    return (; model=MODEL, task_id=TASK_ID, target, workers=WORKERS, r_max=R_MAX, global_min, trials)
end
