# Benchmarks

The benchmarks compare `BigHOPs.jl` samplers against their official implementations, called through [PythonCall.jl](https://github.com/JuliaPy/PythonCall.jl). Every command below is run from this `benchmarks/` folder.

```
benchmarks/
  CondaPkg.toml   the Python packages of the official implementations
  benchmark_code/
    virtual_benchmark.jl  VirtualBenchmarkExecutor, tested by test/runtests.jl
    counting_ones/  counting_ones.jl, dehb_python.jl, bohb_python.jl, plot_dehb_comparison.jl, plot_bohb_comparison.jl
    cifar10/        cifar10.py, hyperband_python.jl, plot_hyperband_comparison.jl
  data/           downloaded data sets
  results/        one folder per comparison (gitignored)
```

## Running

`dehb_python.jl` compares `DEHB` against automl/DEHB on 32+32 Stochastic Counting Ones, and `bohb_python.jl` compares `BOHB` against automl/HpBandSter on 8+8. Each takes the implementation (`ours` or `automl`), the number of binary and of continuous hyperparameters, and the first and last repeat:

```sh
julia --project=. benchmark_code/counting_ones/dehb_python.jl ours 32 32 1 50
julia --project=. benchmark_code/counting_ones/bohb_python.jl automl 8 8 1 50
```

Each repeat is saved to `results/<comparison>/counting_ones_<ncat>cat_<ncont>cont_<implementation>/repeat_<k>.jld2` when it finishes, and repeats that already have a result are skipped.

`hyperband_python.jl` compares `Hyperband` and `ASHA` against automl/HpBandSter's `HyperBand` on the CIFAR-10 experiment of Li et al. (2018), training on a GPU with PyTorch. It takes the implementation (`hyperband`, `asha` or `hpbandster`) and the first and last repeat, downloads CIFAR-10 to `data/cifar10/` on first use, and saves each repeat to `results/hyperband_comparison/cifar10_<implementation>/repeat_<k>.jld2`:

```sh
julia --project=. benchmark_code/cifar10/hyperband_python.jl hyperband 1 10
```

## Plotting

```sh
julia --project=. benchmark_code/counting_ones/plot_dehb_comparison.jl
julia --project=. benchmark_code/counting_ones/plot_bohb_comparison.jl
julia --project=. benchmark_code/cifar10/plot_hyperband_comparison.jl
```

The figures are written to `docs/src/figures/`.
