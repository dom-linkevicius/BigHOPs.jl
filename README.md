# BigHOPs

[![CI](https://github.com/dom-linkevicius/BigHOPs.jl/actions/workflows/ci.yml/badge.svg?branch=master)](https://github.com/dom-linkevicius/BigHOPs.jl/actions/workflows/ci.yml?query=branch%3Amaster)
[![codecov](https://codecov.io/gh/dom-linkevicius/BigHOPs.jl/graph/badge.svg)](https://codecov.io/gh/dom-linkevicius/BigHOPs.jl)
[![docs](https://img.shields.io/badge/docs-dev-blue.svg)](https://dom-linkevicius.github.io/BigHOPs.jl/dev/)

## Introduction

BigHOPs.jl is a hyperparameter optimization library meant to be used in situations where individual function evaluations are costly. The package implements executors (which control how individual functions are evaluated) and samplers (which control how the hyperparameters are chosen), allowing for different composition of executors and samplers, depending on the optimization problem and available resources. The package is still under development and some of the features or implementations may change.

### Installation

```julia
using Pkg
Pkg.add("BigHOPs")
```

Plotting lives in an extension, so `summaryplot` additionally needs `CairoMakie` and `AlgebraOfGraphics` installed and loaded.

### Executors
The package implements three different executors, meant for different scenarios:
- `Serial`, which runs the objective evaluations sequentially, mostly for development and testing purposes
- `Threaded`, which runs the objective evaluations over the specified number of threads, meant for intermediate sized jobs
- `DistributedQueue` meant for the biggest jobs, usually on a compute cluster, running the objective evaluations over different processes (one function evaluation per spawned process), requiring the specification of how those processes should be created (e.g. each process should have 12 threads).

### Samplers
The package currently implements the following samplers:
- `RandomSampler`, which selects the parameters randomly
- quasi-random samplers, which spread the samples over the parameter space more evenly than independent random draws:
  - `LHSampler`, which is a Latin Hypercube sampler, aiming to maximally spread out `n` samples in the parameter space
  - `SobolSampler`, which takes each sample as the next point of a randomly shifted Sobol sequence, so it needs no fixed number of samples and stays evenly spread as more are drawn
- `Hyperband`, which runs brackets of trials, using a different number of resources to train them and promoting best trials within a bracket, until the bracket reaches its resource limit
- `ASHA`, which is the asynchronous version of successive halving, running a single bracket that keeps growing and promoting a trial as soon as it is among the best of its rung, rather than waiting for the rung to finish, until the trials have used a given budget of resources
- `DEHB`, a modified version of `Hyperband` where, after the first iteration, trials are not simply promoted between rungs but undergo differential evolution and can reach a better ceiling on larger search spaces
- `BOHB`, a modified version of `Hyperband` where, once enough trials have completed, the first rung of each bracket is drawn from kernel density estimates of the best and the remaining trials rather than at random, while promotions are as in `Hyperband`
- `GPSampler`, which models the objective as a Gaussian process, updated after every completed trial, and chooses each new trial from that model, for example by Thompson sampling (`ThompsonSampling`)

## Convenience functionality

BigHOPs.jl provides some convenience functionality, such as
- tracking the status of individual trials, such that individual trial failures would not crash the whole optimization run, but should provide enough information to diagnose and reproduce them
- saving results after each `k` trials in a user specified directory, such that after unexpected crashes and failures it would be possible to easily resume an optimization run
- stopping a run once a time limit is reached (`time_cap`), or once a given number of completed trials in a row fail to improve the best value (`patience`)
- conversion of hyperparameter optimization results into a `DataFrames.DataFrame` for easier downstream analysis
- summary plotting (via a `CairoMakie` extension), showing scatter plots of the objective value against each hyperparameter (with marginal histograms), the objective value over trial id, and the best value found so far over trial id
- `Stateful` optimization functions, which allow continuation of training from a previous state in samplers such as `Hyperband` or `ASHA`, amortizing some of the optimization costs, as well as allowing saving of data of interest via the `post_artefact`

## Sample code

```julia
using BigHOPs
using DataFrames: DataFrame
using Random

# The objective receives all hyperparameters as one NamedTuple `x` -- the sampler's
# resource level is `x.r`. Bigger `x.r` means more noisy samples averaged together, so the
# estimate sharpens as more resource is spent. Wrapped in `Stateful`, so a trial promoted to
# a higher `x.r` only pays for the *extra* samples, continuing from `pre_artefact` instead of
# restarting from scratch.
function noisy_bowl(x; pre_artefact=nothing)
    x.a > 4.5 && error("simulated failure for a > 4.5 -- BigHOPs marks this a Failed trial and keeps going")
    n_done, total = pre_artefact === nothing ? (0, 0.0) : pre_artefact
    centre = x.kernel == "rbf" ? 3.0 : -1.0
    loss = x.act(x.a - centre)^2 + (log10(x.lr) + 2.5)^2 + (x.degree - 3)^2
    n_new = x.r - n_done
    total += sum(loss + 0.5randn() for _ in 1:n_new)
    n_done += n_new
    return total / n_done, (n_done, total)
end

# `transform` must be a named function: checkpoints store functions by name, so an anonymous
# `u -> 10.0^u` would not survive a reload.
candidates = (
    a=Continuous(-5.0, 5.0),                  # uniform over [-5, 5]
    lr=Continuous(-4, -1; transform=exp10),   # log-uniform over [1e-4, 1e-1]
    degree=Ordinal([1, 2, 3, 4, 5]),          # ordered, so 2 lies between 1 and 3
    kernel=Nominal(["rbf", "linear"]),        # unordered, no level is "between" any other
    act=Nominal(Function[tanh, abs]),         # values can be functions; plots label them by name
)

# iterations=2 replays the whole bracket schedule twice: 8 brackets, 130 trials in total.
ho = Hyperoptimizer(Stateful(noisy_bowl), candidates, Hyperband(R=27, iterations=2))

# save_path/save_every checkpoint the run every 10 trials told -- after a crash, resume with
# `ho = load_hyperoptimizer(Stateful(noisy_bowl), "ho_checkpoint.jld2")`, then `run!` again.
run!(ho; executor=Threaded(), save_every=10, save_path="ho_checkpoint.jld2")

printmin(ho)     # best trial found so far
DataFrame(ho)    # every trial (including any Failed ones), with its parameters and value

using CairoMakie, AlgebraOfGraphics  # summaryplot needs both loaded to activate the extension
# figure/axis/scatter/histogram/line all pass through
fig = summaryplot(ho; figure=(; size=(1200, 600), fontsize=28),
                  axis=(; xticklabelsize=28, yticklabelsize=28, titlesize=22))
for ax in fig.content  # thin out the ticks, leaving the categorical panels' labels alone
    ax isa Axis || continue
    ax.yticks = WilkinsonTicks(3)
    if !(ax.xticks[] isa Tuple)
        ax.xticks = WilkinsonTicks(3)
    end
end
```

![Sample summaryplot output](docs/src/assets/summaryplot.png)

## Provenance

- BigHOPs.jl started as a fork of, and was inspired by, [Hyperopt.jl](https://github.com/baggepinnen/Hyperopt.jl), but has since been rewritten essentially from the ground up to address some of the perceived limitations of that package.
- This package was written with significant assistance of Claude Code.
