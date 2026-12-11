using BigHOPs
using Downloads
using JLD2
using PythonCall
using StableRNGs

const IMPL = ARGS[1]
IMPL in ("hyperband", "asha", "hpbandster") || error("implementation must be hyperband, asha or hpbandster, got $IMPL")
const REPEATS = parse(Int, ARGS[2]):parse(Int, ARGS[3])
const DEVICE = get(ENV, "CIFAR10_DEVICE", "cuda")
const R = 256
const ETA = 4
const ITERATIONS = 3
const BUDGET = 63
const DATA = joinpath(@__DIR__, "..", "..", "data", "cifar10", "cifar-10-binary.tar.gz")
const RESULTS = joinpath(@__DIR__, "..", "..", "results", "hyperband_comparison", "cifar10_$(IMPL)")

pyimport("sys").path.insert(0, @__DIR__)
const CIFAR10 = pyimport("cifar10")

log_uniform(lo, hi) = Continuous(log10(lo), log10(hi); transform=exp10)
const CANDIDATES = (learning_rate=log_uniform(5e-5, 5), conv1_l2=log_uniform(5e-5, 5), conv2_l2=log_uniform(5e-5, 5),
                    conv3_l2=log_uniform(5e-5, 5), fc4_l2=log_uniform(5e-3, 500), lr_reductions=Ordinal(0:3),
                    lrn_scale=log_uniform(5e-6, 5), lrn_power=Continuous(0.01, 3))

function objective(p; pre_artefact=nothing)
    config = pydict(Dict(String(k) => v for (k, v) in pairs(p) if k !== :r))
    state = pre_artefact === nothing ? nothing : pybytes(pre_artefact.state)
    val_error, test_error, new_state = CIFAR10.train(config, CIFAR10.iterations(p.r), state, Int(hash(p) % 0x7fffffff))
    post_artefact = (state=pyconvert(Vector{UInt8}, new_state), test_error=pyconvert(Float64, test_error))
    return pyconvert(Float64, val_error), post_artefact
end

function run_ours(repeat)
    inner = RandomSampler(StableRNG(repeat))
    if IMPL == "hyperband"
        ho = Hyperoptimizer(Stateful(objective), CANDIDATES, Hyperband(R=R, η=ETA, iterations=ITERATIONS, inner=inner))
    else
        ho = Hyperoptimizer(Stateful(objective), CANDIDATES, ASHA(R=R, η=ETA, inner=inner); budget=BUDGET)
    end
    run!(ho; executor=Serial(), show_progress=false)
    told = filter(e -> !ismissing(e.value), ho.runs)
    return (r=UInt16[e.params.r for e in told], val_error=Float32[e.value for e in told],
            test_error=Float32[e.post_artefact.test_error for e in told])
end

function run_hpbandster(repeat)
    r, val_error, test_error = CIFAR10.run_hpbandster(repeat, ETA, (BigHOPs._smax(R, 1, ETA) + 1) * ITERATIONS)
    return (r=UInt16.(pyconvert(Vector{Int}, r)), val_error=Float32.(pyconvert(Vector{Float64}, val_error)),
            test_error=Float32.(pyconvert(Vector{Float64}, test_error)))
end

if !isfile(DATA)
    mkpath(dirname(DATA))
    Downloads.download("https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz", DATA * ".tmp")
    mv(DATA * ".tmp", DATA)
end
CIFAR10.load(DATA, DEVICE)

mkpath(RESULTS)
for repeat in REPEATS
    path = joinpath(RESULTS, "repeat_$repeat.jld2")
    isfile(path) && continue
    elapsed = @elapsed trials = IMPL == "hpbandster" ? run_hpbandster(repeat) : run_ours(repeat)
    JLD2.jldsave(path * ".tmp"; r_max=R, trials)
    mv(path * ".tmp", path; force=true)
    println("$(IMPL) repeat=$repeat  $(round(elapsed; digits=1))s  trials=$(length(trials.r))  " *
            "budget/R=$(round(sum(Float64, trials.r) / R; digits=1))  " *
            "best validation error=$(minimum(trials.val_error))")
    flush(stdout)
end
