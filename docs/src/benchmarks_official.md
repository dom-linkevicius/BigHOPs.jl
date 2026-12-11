# Benchmarks against official implementations

These benchmarks run a `BigHOPs.jl` sampler next to the official implementation from its source publication, on a problem from the original paper, aiming to provide a quick sanity check that our implementations are broadly faithful. The code used to run them can be found [here](https://github.com/dom-linkevicius/BigHOPs.jl/tree/master/benchmarks). 

```@raw html
<details class="details custom-block"><summary>DEHB on Stochastic Counting Ones</summary>
```

![DEHB against automl/DEHB on Stochastic Counting Ones, 64 dimensions](figures/counting_ones_64d_dehb_comparison.png)

The problem is the 64-dimensional Stochastic Counting Ones of Figure 6 of [Awad2021](@citet), with 32 binary hyperparameters $X_{cat}$ and 32 continuous hyperparameters $X_{cont}$ in $[0, 1]$, so $d = 64$. The objective is

```math
f(x) = -\left(\sum_{x \in X_{cat}} x + \sum_{x \in X_{cont}} \mathbb{E}_b[B_{p=x}]\right)
```

where $\mathbb{E}_b[B_{p=x}]$ is the mean of $b$ samples from a Bernoulli distribution with success probability $x$. The number of samples $b$ is the resource, so a low-resource evaluation is a noisy one. The optimum sets every hyperparameter to $1$, where $f = -64$.

The metric is the validation regret $\rho = \frac{f(x_{inc}) + d}{d}$, where $f(x_{inc})$ is the noisy measured score of the incumbent, so $0$ is the optimum and $1$ the worst case. A trial becomes the incumbent when its resource level is at least the incumbent's and it measures a lower score. The regret is plotted against the budget spent, in units of full evaluations at $b = 1458$.

Our sampler, with the settings of the experiment code of [Awad2021](@citet), is

```julia
DEHB(R=1458, η=3, r_min=18, iterations=477, F=0.5, crossover=0.5)
```

which runs $10^4$ full evaluations. Version 0.1.2 of [automl/DEHB](https://github.com/automl/DEHB), the official package, is called through [PythonCall.jl](https://github.com/JuliaPy/PythonCall.jl) with the same settings and number of brackets. Each implementation is run 50 times with different seeds and evaluates the same 89,199 trials per run. The left panel shows the mean and its standard error, which is the metric of choice in some papers, and the right panel shows the median and interquartile range, since a few unlucky runs can skew the mean.

Our `DEHB` reaches $\rho = 0.011$ at $10^4$ full evaluations, against $\rho = 0.025$ for `automl/DEHB`. Their package departs from the paper in three places, where we follow the paper as it seemed to be the more reasonable alternative:

```@raw html
<ol>
<li>code: a parent pool with fewer than three members is filled with new mutants built from the global population.<br>
paper: the missing parents are sampled from the global population (Section 4.2).</li>
<li>code: crossover takes a coordinate from the mutant only when no other coordinate was taken.<br>
paper: crossover always takes one randomly chosen coordinate from the mutant (Appendix A of the <a href="https://arxiv.org/abs/2105.09821">arXiv version</a>).</li>
<li>code: out-of-range values are reset after crossover.<br>
paper: out-of-range values are reset in the mutant, before crossover (Appendix A of the <a href="https://arxiv.org/abs/2105.09821">arXiv version</a>).</li>
</ol>
```

```@raw html
</details>
```

```@raw html
<details class="details custom-block"><summary>BOHB on Stochastic Counting Ones</summary>
```

![BOHB against automl/HpBandSter on Stochastic Counting Ones, 16 dimensions](figures/counting_ones_16d_bohb_comparison.png)

The problem is the 16-dimensional Stochastic Counting Ones of Figure 3 of [Falkner2018](@citet), with 8 binary hyperparameters $X_{cat}$ and 8 continuous hyperparameters $X_{cont}$ in $[0, 1]$, so $d = 16$. The objective is

```math
f(x) = -\left(\sum_{x \in X_{cat}} x + \sum_{x \in X_{cont}} \mathbb{E}_b[B_{p=x}]\right)
```

where $\mathbb{E}_b[B_{p=x}]$ is the mean of $b$ samples from a Bernoulli distribution with success probability $x$. The number of samples $b$ is the resource, so a low-resource evaluation is a noisy one. The optimum sets every hyperparameter to $1$, where $f = -16$.

The metric is the validation regret $\rho = \frac{f(x_{inc}) + d}{d}$, where $f(x_{inc})$ is the noisy measured score of the incumbent, so $0$ is the optimum and $1$ the worst case. A trial becomes the incumbent when its resource level is at least the incumbent's and it measures a lower score. The regret is plotted against the budget spent, in units of full evaluations at $b = 729$.

Our sampler, with the settings of the experiment code of [Falkner2018](@citet), is

```julia
BOHB(R=729, η=3, r_min=9, iterations=477)
```

which runs $10^4$ full evaluations. Version 0.7.4 of [automl/HpBandSter](https://github.com/automl/HpBandSter), the official package, is called through [PythonCall.jl](https://github.com/JuliaPy/PythonCall.jl) with the same settings and number of brackets. Each implementation is run 50 times with different seeds and evaluates the same 89,199 trials per run. The left panel shows the mean and its standard error, which is the metric of choice in some papers, and the right panel shows the median and interquartile range, since a few unlucky runs can skew the mean.

At $10^4$ full evaluations, the mean $\rho$ is $1.3 \cdot 10^{-3}$ for our `BOHB` against $4.3 \cdot 10^{-5}$ for `automl/HpBandSter`, and the median is $0$ for both. Our mean is raised by one run that settles on the wrong value of one binary hyperparameter, at $\rho = 1/16$; the other 49 runs average $2.1 \cdot 10^{-5}$. Their package departs from the paper in one place, where we follow the paper:

```@raw html
<ul>
<li>Code: the categorical kernel counts only the categories present in the data, so once all good configurations share a value, a candidate with any other value gets an infinite good density and is always picked.</li>
<li>Paper: the Aitchison–Aitken kernel, which spreads its bandwidth over the other categories of the hyperparameter (Appendix D of the <a href="https://arxiv.org/abs/1807.01774">arXiv version</a>).</li>
</ul>
```

With their kernel swapped into our `BOHB`, it performs the same as `automl/HpBandSter` (results not shown).

```@raw html
</details>
```

```@raw html
<details class="details custom-block"><summary>Hyperband and ASHA on CIFAR-10</summary>
```

![Hyperband and ASHA against automl/HpBandSter on CIFAR-10](figures/cifar10_hyperband_comparison.png)

The problem is the CIFAR-10 experiment of Figure 4(a) of [Li2018](@citet), which tunes 8 hyperparameters of a small cuda-convnet network (Table 3):

1. Learning rate
2. L2 penalty of the first convolutional layer
3. L2 penalty of the second convolutional layer
4. L2 penalty of the third convolutional layer
5. L2 penalty of the fully connected layer
6. Number of learning rate reductions
7. Scale of the local response normalisation
8. Power of the local response normalisation

The network is trained on 40,000 images, with 10,000 held out for validation and the 10,000 test images for testing. Details the paper leaves open, such as the initialisation and the mini-batch order, follow Caffe's [cifar10_full](https://github.com/BVLC/caffe/tree/master/examples/cifar10) example. The resource is the number of training iterations, up to $R$ = 30,000 mini-batches of 100 images.

Our samplers are

```julia
Hyperband(R=256, η=4, iterations=3)
ASHA(R=256, η=4)
```

where $R = 256$ is mapped onto the 30,000 iterations, rather than the paper's $R = 300$, so that every resource level is a power of $\eta = 4$. `ASHA` is given `budget=63` in `Hyperoptimizer`, the $63R$ that the 3 iterations of `Hyperband` use.

Hyperband has no official package, so our `Hyperband` is compared with the `HyperBand` optimizer of version 0.7.4 of [automl/HpBandSter](https://github.com/automl/HpBandSter), called through [PythonCall.jl](https://github.com/JuliaPy/PythonCall.jl) with the same settings and number of brackets. `automl/HpBandSter` has no ASHA [Li2020](@cite), so our `ASHA` is shown alongside for reference. Our samplers resume a promoted trial from its parent's checkpoint, while `automl/HpBandSter` retrains it from scratch; the budget counts each trial's full resource level in both cases. Each implementation is run 10 times with different seeds, on one GPU with a single worker. `Hyperband` and `automl/HpBandSter` evaluate 1,386 trials per run, and `ASHA` between 2,577 and 3,964. The left panel shows the mean and its standard error, and the right panel shows the median and interquartile range.

At $63R$, the mean test error is 0.209 for our `Hyperband`, 0.204 for our `ASHA` and 0.207 for `automl/HpBandSter`, broadly consistent with the final test errors of about 0.20–0.205 in [Li2018](@citet) and [Li2020](@citet).
```@raw html
</details>
```
