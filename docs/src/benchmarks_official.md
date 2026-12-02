# Benchmarks against official implementations

These benchmarks run a `BigHOPs.jl` sampler next to the official implementation from its source publication, on the same problem and setup. The code used to run them can be found [here](https://github.com/dom-linkevicius/BigHOPs.jl/tree/master/benchmarks).

```@raw html
<details class="details custom-block"><summary>DEHB on Stochastic Counting Ones</summary>
```

![DEHB against automl/DEHB on Stochastic Counting Ones, 64 dimensions](figures/counting_ones_64d_dehb_comparison.png)

Our `DEHB` and version 0.1.2 of [automl/DEHB](https://github.com/automl/DEHB), the official package, called through [PythonCall.jl](https://github.com/JuliaPy/PythonCall.jl), are run on the Stochastic Counting Ones problem of [Falkner2018](@citet) with 32 binary and 32 continuous hyperparameters, as in Figure 6 of [Awad2021](@citet). The objective is minus the number of binary ones plus the continuous hyperparameters' Bernoulli means, each estimated from $b$ samples, so $b$ is the resource. The setup follows the experiment code of [Awad2021](@citet): resource levels from $18$ to $1458$ samples with $\eta = 3$, the default DE settings, and $10^4$ full evaluations per run. Each implementation is run 50 times and evaluates the same 89,199 trials per run. The curves show the mean validation regret of [Awad2021](@citet), the normalized measured score of the incumbent, and its standard error.

Our `DEHB` reaches a regret of $0.011$ at $10^4$ full evaluations, against $0.025$ for `automl/DEHB`. The package departs from the paper in three places, where we follow the paper: it fills a parent pool with fewer than three members with new mutants built from the global population, where the paper samples the missing parents from the global population (Section 4.2); its crossover takes a coordinate from the mutant only when no other was taken, where the paper always takes one; and it resets out-of-range values after crossover rather than in the mutant before it (both in Appendix A of the [arXiv version](https://arxiv.org/abs/2105.09821)).

```@raw html
</details>
```
