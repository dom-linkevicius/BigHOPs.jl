using BigHOPs
using JLD2
using Logging
using PythonCall
using StableRNGs

include(joinpath(@__DIR__, "..", "virtual_benchmark.jl"))
include(joinpath(@__DIR__, "..", "gp_sampler.jl"))

const SAMPLERS = ("random", "hyperband", "asha", "bohb", "dehb", "gp")
const REPEATS = parse(Int, ARGS[1]):parse(Int, ARGS[2])
const ROWS = split.(strip.(readlines(joinpath(@__DIR__, "problems.csv"))[2:end]), ",")
const TIME_LIMITS = Dict(String(name) => parse(Float64, limit) for (name, limit) in ROWS)
const PROBLEMS = length(ARGS) > 2 ? ARGS[3:end] : [String(first(row)) for row in ROWS]
const UNKNOWN = setdiff(PROBLEMS, keys(TIME_LIMITS))
isempty(UNKNOWN) || error("unknown problems $(join(UNKNOWN, ", ")), see problems.csv")
const MAIN_FIDELITIES = Dict("lr" => "iter", "svm" => "subsample", "rf" => "n_estimators", "xgb" => "n_estimators",
                             "nn" => "iter")
const ETA = 3
const UNBOUNDED = 10^6
const RESULTS = joinpath(@__DIR__, "..", "..", "results", "hpobench")

pyimport("warnings").filterwarnings("ignore", "", pybuiltins.UserWarning, "sklearn.experimental.enable_hist_gradient_boosting")
const TABULAR_BENCHMARK = pyimport("hpobench.benchmarks.ml.tabular_benchmark").TabularBenchmark
const DATA_DIR = joinpath(@__DIR__, "..", "..", "data", "hpobench")

struct Problem
    name::String
    time_limit::Float64
    benchmark::Py
    candidates::NamedTuple
    main_fidelity::String
    max_fidelity::Float64
    integer_fidelity::Bool
    R::Int
end

function Problem(name)
    model, task_id = split(name, "_")
    benchmark = TABULAR_BENCHMARK(model=String(model), task_id=parse(Int, task_id), data_dir=DATA_DIR)
    candidates = NamedTuple(Symbol(pyconvert(String, hp.name)) => Ordinal(pyconvert(Vector{Float64}, hp.sequence))
                            for hp in benchmark.get_configuration_space(seed=1).get_hyperparameters())
    main_fidelity = MAIN_FIDELITIES[model]
    fidelity = benchmark.get_fidelity_space(seed=1).get_hyperparameter(main_fidelity)
    levels = pyconvert(Vector{Float64}, fidelity.sequence)
    R = ETA^(-trunc(Int, log(first(levels) / last(levels)) / log(ETA)))
    integer_fidelity = pyisinstance(fidelity.default_value, pybuiltins.int)
    return Problem(name, TIME_LIMITS[name], benchmark, candidates, main_fidelity, last(levels), integer_fidelity, R)
end

fidelity_value(problem, r) = problem.integer_fidelity ? trunc(Int, problem.max_fidelity * r / problem.R) :
                             problem.max_fidelity * r / problem.R

function objective(problem, p)
    configuration = pydict(Dict(String(name) => p[name] for name in keys(problem.candidates)))
    fidelity = pydict(Dict(problem.main_fidelity => fidelity_value(problem, get(p, :r, problem.R))))
    result = problem.benchmark.objective_function(configuration=configuration, fidelity=fidelity)
    runs = collect(result["info"].values())
    test_error = sum(1 - pyconvert(Float64, run["test_scores"]["acc"]) for run in runs) / length(runs)
    post_artefact = (training_time=pyconvert(Float64, result["cost"]), test_error=test_error)
    return pyconvert(Float64, result["function_value"]), post_artefact
end

function make(problem, sampler, seed)
    stateful = Stateful((p; pre_artefact=nothing) -> objective(problem, p))
    candidates, R = problem.candidates, problem.R
    inner = RandomSampler(StableRNG(seed))
    sampler == "random" && return Hyperoptimizer(stateful, candidates; sampler=inner, n=UNBOUNDED)
    sampler == "hyperband" &&
        return Hyperoptimizer(stateful, candidates, Hyperband(R=R, η=ETA, iterations=UNBOUNDED, inner=inner))
    sampler == "asha" && return Hyperoptimizer(stateful, candidates, ASHA(R=R, η=ETA, inner=inner); budget=UNBOUNDED)
    sampler == "bohb" &&
        return Hyperoptimizer(stateful, candidates, BOHB(R=R, η=ETA, iterations=UNBOUNDED, rng=StableRNG(seed)))
    if sampler == "dehb"
        dehb = DEHB(R=R, η=ETA, iterations=UNBOUNDED, rng=StableRNG(seed))
        return with_logger(() -> Hyperoptimizer(stateful, candidates, dehb), NullLogger())
    end
    return Hyperoptimizer(stateful, candidates; sampler=gp_sampler(StableRNG(seed)), n=UNBOUNDED)
end

virtual_seconds(executor, t) = (t - executor.origin).value / 1000

function run_repeat(problem, sampler, seed, time_cap)
    ho = make(problem, sampler, seed)
    executor = VirtualBenchmarkExecutor(1)
    patience = startswith(sampler, "gp") ? 100 : nothing
    run!(ho; executor, time_cap, interrupt=true, show_progress=false, patience)
    told = filter(e -> e.status == BigHOPs.Completed, ho.runs)
    return (r=UInt16[get(e.params, :r, problem.R) for e in told], val_error=Float64[e.value for e in told],
            test_error=Float64[e.post_artefact.test_error for e in told],
            finish=Float64[virtual_seconds(executor, e.metadata[:end_time]) for e in told])
end

result_path(name, sampler, repeat) = joinpath(RESULTS, name, sampler, "repeat_$repeat.jld2")

function run_problem(name)
    problem = Problem(name)
    for sampler in SAMPLERS
        all(repeat -> isfile(result_path(name, sampler, repeat)), REPEATS) && continue
        println("=== $name $sampler $(Libc.strftime("%F %T", time()))")
        run_repeat(problem, sampler, 0, min(2_000.0, problem.time_limit))
        mkpath(dirname(result_path(name, sampler, first(REPEATS))))
        for repeat in REPEATS
            path = result_path(name, sampler, repeat)
            isfile(path) && continue
            elapsed = @elapsed trials = run_repeat(problem, sampler, repeat, problem.time_limit)
            JLD2.jldsave(path * ".tmp"; time_limit=problem.time_limit, r_max=problem.R, trials)
            mv(path * ".tmp", path; force=true)
            println("$name $sampler repeat=$repeat  $(round(elapsed; digits=1))s  trials=$(length(trials.r))  " *
                    "last finish=$(round(Int, maximum(trials.finish)))s  best validation error=$(minimum(trials.val_error))")
            flush(stdout)
        end
    end
end

for name in PROBLEMS
    all(isfile(result_path(name, sampler, repeat)) for sampler in SAMPLERS, repeat in REPEATS) && continue
    run_problem(name)
    GC.gc()
end
