# Algorithm comparison benchmarks

!!! warning "Default settings"
    Currently all samplers in the below benchmarks use their default settings for all problems. Some samplers can be highly sensitive to hyper-parameters, e.g. BOHB currently performs relatively the worst as it approaches the training time limit. Specifically, BOHB is sensitive to its minimum bandwidth on these problems, where every hyperparameter takes values from a grid: raising it from the default $10^{-3}$ to $10^{-1}$ moves BOHB from last to among the best. However, if we only tuned the hyper-parameters for BOHB, the comparison would not be fair. Therefore, for now, we kept the default parameters for all of the samplers in this benchmark (except GP, which refits its kernel hyper-parameters). To track the development of a fairer comparison where the hyper-parameters of all the samplers are tuned see [#142](https://github.com/dom-linkevicius/BigHOPs.jl/issues/142).

This benchmark compares `BigHOPs.jl` samplers on the tabular problems from HPOBench [Eggensperger2021](@cite). The code used to run it can be found in the [GitHub repository](https://github.com/dom-linkevicius/BigHOPs.jl/tree/master/benchmarks).

![Mean rank and mean normalized regret of the samplers over the HPOBench tabular problems](figures/hpobench_ranks.png)

```@raw html
<details class="details custom-block"><summary>HPOBench tabular benchmarks</summary>
```

We use the 114 tabular machine-learning benchmarks from HPOBench, each tuning one model on an OpenML task, where the meaning of resource depends on the problem type:
- 29 logistic regression tasks, resource -- number of iterations
- 29 support vector machine tasks, resource -- the fraction of training data
- 28 random forest tasks, resource -- the number of trees
- 20 gradient-boosted trees tasks, resource -- the number of trees
- 8 multilayer perceptron tasks, resource -- the number of iterations

HPOBench raw benchmarks train a model on every evaluation. To avoid this compute cost we only used the tabular benchmarks, which look up results precomputed over a grid of hyperparameters and fidelities.

```@raw html
</details>
```

```@raw html
<details class="details custom-block"><summary>How HPOBench was used</summary>
```

The tables are queried through [PythonCall.jl](https://github.com/JuliaPy/PythonCall.jl) with HPOBench at commit [47bf141](https://github.com/automl/HPOBench/tree/47bf141f79e6bdfb26d1f1218b5d5aac09d7d2ce). The objective is the validation error, averaged over 5 seeds, and any fidelity other than the resource is kept at its maximum. Resource levels are mapped onto the fidelity as in HPOBench experiments with [automl/HpBandSter](https://github.com/automl/HpBandSter).

The used time limits come from the HPOBench code, and a run also stops once 1000 completed trials in a row fail to improve its best validation error.

```@raw html
</details>
```

```@raw html
<details class="details custom-block"><summary>Left panel</summary>
```

The panel shows the rank a single run of a sampler can expect, rather than the rank of curves averaged over different seeds (as one bad run can drag down the average curve). Specifically, to get the rankings we take a sampling approach:
- The incumbent of a run is the trial at the highest resource level so far with the lowest validation error among those.
- On each problem, for the whole comparison one run per sampler is drawn at random, and the samplers are ranked by the validation errors of their incumbents over time, with ties sharing the mean rank.
- 5,000 comparison samples were drawn, and the ranks are averaged over the draws and then over problems.

Time is shown as a fraction of the time limit of each problem, and a lower rank is better. The shaded bands are 95% bootstrap intervals of the mean rank, resampling both the problems and the runs on each problem.

```@raw html
</details>
```

```@raw html
<details class="details custom-block"><summary>Right panel</summary>
```

The panel shows the normalized regret of the incumbent,

```math
\rho = \frac{y_{inc} - y_{min}}{y_{max} - y_{min}}
```

where $y_{inc}$ is the validation error of the incumbent, and $y_{min}$ and $y_{max}$ are the lowest and highest validation errors in the table of the problem at the maximum fidelity, so $0$ is the best configuration and $1$ the worst. A run without a completed trial counts as $\rho = 1$. The regret is averaged over the runs on each problem and then over problems.

Time is shown as a fraction of the time limit of each problem, and a lower regret is better. The shaded bands are 95% bootstrap intervals of the mean regret, resampling both the problems and the runs on each problem.

```@raw html
</details>
```

```@raw html
<details class="details custom-block"><summary>Caveats</summary>
```

Since we only use the tabular benchmarks, they return both the validation errors and the time it took to train the model, so the elapsed time is the training time given by the table, plus the time the sampler takes to propose each trial.

The surrogate benchmarks of HPOBench also avoid the compute cost of training, but, at the time of writing, they could not be downloaded due to dead links.

```@raw html
</details>
```