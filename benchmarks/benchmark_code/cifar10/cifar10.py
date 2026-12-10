import io
import logging
import tarfile
import time

import ConfigSpace as CS
import hpbandster.core.nameserver as hpns
import numpy as np
import torch
import torch.nn.functional as F
from hpbandster.core.worker import Worker
from hpbandster.optimizers import HyperBand

logging.basicConfig(level=logging.ERROR)

R_UNITS = 256
R_ITERATIONS = 30000
BATCH = 100
MOMENTUM = 0.9
LAYERS = (((32, 3, 5, 5), 1e-4), ((32, 32, 5, 5), 1e-2), ((64, 32, 5, 5), 1e-2), ((10, 1024), 1e-2))

_data = {}
_progress = {"evaluations": 0, "start": time.time()}


def iterations(r):
    return round(r * R_ITERATIONS / R_UNITS)


def _read(tar, name):
    raw = np.frombuffer(tar.extractfile("cifar-10-batches-bin/" + name).read(), dtype=np.uint8).reshape(-1, 3073)
    return raw[:, 1:].reshape(-1, 3, 32, 32), raw[:, 0].astype(np.int64)


def load(path, device):
    with tarfile.open(path, "r:gz") as tar:
        batches = [_read(tar, "data_batch_%d.bin" % i) for i in range(1, 6)]
        x_test, y_test = _read(tar, "test_batch.bin")
    x = np.concatenate([b[0] for b in batches])
    y = np.concatenate([b[1] for b in batches])
    rng = np.random.default_rng(0)
    val = np.sort(np.concatenate([rng.choice(np.flatnonzero(y == c), 1000, replace=False) for c in range(10)]))
    train = np.setdiff1d(np.arange(len(y)), val)
    mean = x[train].mean(axis=0).astype(np.float32)
    for split, xs, ys in (("train", x[train], y[train]), ("val", x[val], y[val]), ("test", x_test, y_test)):
        _data[split] = (torch.from_numpy(xs.astype(np.float32) - mean).to(device), torch.from_numpy(ys).to(device))
    _data["device"] = device


def _lrn(x, scale, power):
    return x * (1 + scale * F.avg_pool2d(x * x, 3, stride=1, padding=1)).pow(-power)


def _forward(p, x, scale, power):
    x = _lrn(F.relu(F.max_pool2d(F.conv2d(x, p[0], p[1], padding=2), 3, 2, ceil_mode=True)), scale, power)
    x = _lrn(F.avg_pool2d(F.relu(F.conv2d(x, p[2], p[3], padding=2)), 3, 2, ceil_mode=True), scale, power)
    x = F.avg_pool2d(F.relu(F.conv2d(x, p[4], p[5], padding=2)), 3, 2, ceil_mode=True)
    return F.linear(x.flatten(1), p[6], p[7])


def _error(p, split, scale, power):
    x, y = _data[split]
    with torch.no_grad():
        wrong = sum((_forward(p, x[i:i + 1000], scale, power).argmax(1) != y[i:i + 1000]).sum().item()
                    for i in range(0, len(y), 1000))
    return wrong / len(y)


def _initial_state(seed):
    generator = torch.Generator().manual_seed(seed)
    params = []
    for shape, std in LAYERS:
        params += [torch.randn(shape, generator=generator) * std, torch.zeros(shape[0])]
    return params, [torch.zeros_like(p) for p in params], 0


def _load_state(state):
    saved = torch.load(io.BytesIO(bytes(state)))
    return saved["params"], saved["momentum"], saved["iteration"]


def _save_state(params, momentum, iteration):
    buffer = io.BytesIO()
    torch.save({"params": [p.detach().cpu() for p in params], "momentum": [m.cpu() for m in momentum],
                "iteration": iteration}, buffer)
    return buffer.getvalue()


def train(config, n_iterations, state, seed):
    params, momentum, start = _initial_state(seed) if state is None else _load_state(state)
    device = _data["device"]
    params = [p.to(device).requires_grad_() for p in params]
    momentum = [m.to(device) for m in momentum]
    penalties = [config["conv1_l2"], 0.0, config["conv2_l2"], 0.0, config["conv3_l2"], 0.0, config["fc4_l2"], 0.0]
    rate_multipliers = [1.0, 2.0] * 4
    step = R_ITERATIONS // (int(config["lr_reductions"]) + 1)
    scale, power = config["lrn_scale"], config["lrn_power"]
    x_train, y_train = _data["train"]
    n_batches = len(y_train) // BATCH
    for t in range(start, n_iterations):
        batch = slice((t % n_batches) * BATCH, (t % n_batches + 1) * BATCH)
        loss = F.cross_entropy(_forward(params, x_train[batch], scale, power), y_train[batch])
        grads = torch.autograd.grad(loss, params)
        rate = config["learning_rate"] * 0.1 ** (t // step)
        with torch.no_grad():
            for p, m, g, penalty, multiplier in zip(params, momentum, grads, penalties, rate_multipliers):
                m.mul_(MOMENTUM).add_(g.add(p, alpha=penalty) if penalty else g, alpha=rate * multiplier)
                p.sub_(m)
        if (t + 1) % 100 == 0 and not torch.isfinite(loss):
            break
    val_error, test_error = _error(params, "val", scale, power), _error(params, "test", scale, power)
    _progress["evaluations"] += 1
    if _progress["evaluations"] % 50 == 0:
        print("%d evaluations  %.0fs" % (_progress["evaluations"], time.time() - _progress["start"]), flush=True)
    return val_error, test_error, _save_state(params, momentum, n_iterations)


def configspace(seed):
    cs = CS.ConfigurationSpace(seed=seed)
    cs.add_hyperparameters([
        CS.UniformFloatHyperparameter("learning_rate", 5e-5, 5, log=True),
        CS.UniformFloatHyperparameter("conv1_l2", 5e-5, 5, log=True),
        CS.UniformFloatHyperparameter("conv2_l2", 5e-5, 5, log=True),
        CS.UniformFloatHyperparameter("conv3_l2", 5e-5, 5, log=True),
        CS.UniformFloatHyperparameter("fc4_l2", 5e-3, 500, log=True),
        CS.UniformIntegerHyperparameter("lr_reductions", 0, 3),
        CS.UniformFloatHyperparameter("lrn_scale", 5e-6, 5, log=True),
        CS.UniformFloatHyperparameter("lrn_power", 0.01, 3),
    ])
    return cs


class CIFAR10Worker(Worker):
    def __init__(self, seed, **kwargs):
        super().__init__(**kwargs)
        self.seed = seed
        self.r, self.val_error, self.test_error = [], [], []

    def compute(self, config_id, config, budget, **kwargs):
        r = int(round(budget))
        val_error, test_error, _ = train(config, iterations(r), None, hash((self.seed,) + tuple(config_id)) & 0x7FFFFFFF)
        self.r.append(r)
        self.val_error.append(val_error)
        self.test_error.append(test_error)
        return {"loss": val_error, "info": {}}


def run_hpbandster(seed, eta, n_iterations):
    np.random.seed(seed)
    run_id = str(seed)
    ns = hpns.NameServer(run_id=run_id, host="127.0.0.1", port=0)
    host, port = ns.start()
    worker = CIFAR10Worker(seed, run_id=run_id, nameserver=host, nameserver_port=port)
    worker.run(background=True)
    hb = HyperBand(configspace=configspace(seed), run_id=run_id, nameserver=host, nameserver_port=port, min_budget=1,
                   max_budget=R_UNITS, eta=eta, ping_interval=3600, result_logger=None)
    hb.run(n_iterations=n_iterations)
    hb.shutdown(shutdown_workers=True)
    ns.shutdown()
    return worker.r, worker.val_error, worker.test_error
