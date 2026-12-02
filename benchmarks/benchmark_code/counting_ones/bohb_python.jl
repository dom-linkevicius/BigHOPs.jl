using JLD2
using Random

include(joinpath(@__DIR__, "counting_ones.jl"))

const IMPL = ARGS[1]
const NCAT = parse(Int, ARGS[2])
const NCONT = parse(Int, ARGS[3])
const REPEATS = parse(Int, ARGS[4]):parse(Int, ARGS[5])
const TARGET = 1e4
const RESULTS = joinpath(@__DIR__, "..", "..", "results", "bohb_comparison", "counting_ones_$(NCAT)cat_$(NCONT)cont_$(IMPL)")

if IMPL == "automl"
    using PythonCall
end

const COUNTING_ONES_PY = """
import logging
import time
import numpy as np
import ConfigSpace as CS
import hpbandster.core.nameserver as hpns
from hpbandster.core.worker import Worker
from hpbandster.optimizers import BOHB

logging.basicConfig(level=logging.ERROR)


class CountingOnes(Worker):
    def __init__(self, ncat, ncont, seed, label, **kwargs):
        super().__init__(**kwargs)
        self.ncat, self.ncont, self.label = ncat, ncont, label
        self.rng = np.random.default_rng(seed)
        self.r, self.value, self.true_regret = [], [], []
        self.start = time.time()

    def compute(self, config_id, config, budget, **kwargs):
        b = int(round(budget))
        cats = [config["cat%d" % i] for i in range(1, self.ncat + 1)]
        conts = [config["cont%d" % j] for j in range(1, self.ncont + 1)]
        value = -(sum(cats) + sum(self.rng.binomial(b, x) / b for x in conts))
        self.r.append(b)
        self.value.append(value)
        self.true_regret.append(1 - (sum(cats) + sum(conts)) / (self.ncat + self.ncont))
        if len(self.r) % 10000 == 0:
            print("%s  progress  %.1fs  trials=%d" % (self.label, time.time() - self.start, len(self.r)), flush=True)
        return {"loss": value, "info": {}}


def run(ncat, ncont, seed, min_budget, max_budget, eta, n_iterations, label):
    np.random.seed(seed)
    cs = CS.ConfigurationSpace(seed=seed)
    cs.add_hyperparameters([CS.CategoricalHyperparameter("cat%d" % i, [0, 1]) for i in range(1, ncat + 1)])
    cs.add_hyperparameters([CS.UniformFloatHyperparameter("cont%d" % j, 0, 1) for j in range(1, ncont + 1)])
    run_id = str(seed)
    ns = hpns.NameServer(run_id=run_id, host="127.0.0.1", port=0)
    host, port = ns.start()
    worker = CountingOnes(ncat, ncont, seed, label, run_id=run_id, nameserver=host, nameserver_port=port)
    worker.run(background=True)
    bohb = BOHB(configspace=cs, run_id=run_id, nameserver=host, nameserver_port=port, min_budget=min_budget,
                max_budget=max_budget, eta=eta, ping_interval=3600, result_logger=None)
    bohb.run(n_iterations=n_iterations)
    bohb.shutdown(shutdown_workers=True)
    ns.shutdown()
    return worker.r, worker.value, worker.true_regret
"""

function run_theirs(repeat)
    namespace = pydict()
    pyexec(COUNTING_ONES_PY, namespace)
    brackets = (BigHOPs._smax(R_MAX, R_MIN, ETA) + 1) * _iterations(TARGET)
    r, value, regret = namespace["run"](NCAT, NCONT, repeat, R_MIN, R_MAX, ETA, brackets, "$(IMPL) $(NCAT)+$(NCONT) repeat=$repeat")
    return (r=UInt16.(pyconvert(Vector{Int}, r)), value=Float32.(pyconvert(Vector{Float64}, value)),
            true_regret=Float32.(pyconvert(Vector{Float64}, regret)))
end

run_ours(repeat) = first(_run_repeat("BOHB", TARGET, repeat, NCAT, NCONT))

mkpath(RESULTS)
for repeat in REPEATS
    path = joinpath(RESULTS, "repeat_$repeat.jld2")
    isfile(path) && continue
    Random.seed!(repeat)
    elapsed = @elapsed trials = IMPL == "automl" ? run_theirs(repeat) : run_ours(repeat)
    JLD2.jldsave(path * ".tmp"; ncat=NCAT, ncont=NCONT, target=TARGET, r_max=R_MAX, trials)
    mv(path * ".tmp", path; force=true)
    println("$(IMPL) $(NCAT)+$(NCONT) repeat=$repeat  $(round(elapsed; digits=1))s  trials=$(length(trials.r))  " *
            "budget/b_max=$(round(sum(Float64, trials.r) / R_MAX; digits=1))  " *
            "best true regret=$(round(minimum(trials.true_regret); digits=5))")
    flush(stdout)
end
