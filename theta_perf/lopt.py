"""Theta's latent-optimisation experiment (notebooks/train.ipynb), with interchangeable step implementations.

`make_problem` reproduces the notebook's setup exactly (SmallCNN, seed, CIFAR-10 split, target, Adam lr).
Each `*_trainer` returns an object with .step(idx) / .eval_forward() so the same driver can time
single steps (bench_step.py) or run to the 66% target (run_lopt.py).
"""

from __future__ import annotations

import time
from contextlib import nullcontext
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from torch.func import functional_call

from .env import DEVICE, ROOT, sync

TARGET = 66.0
BATCH_SIZE = 128
MAX_STEPS = 10_000
EVAL_EVERY = 10
ADAM_LR = 0.003
SHELL_STEPS = 1500


class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=2), nn.ReLU(),
            nn.Conv2d(16, 32, 3, padding="same"), nn.ReLU(),
            nn.Conv2d(32, 32, 3, padding="same"), nn.ReLU(),
            nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(32, 10))

    def forward(self, x):
        return self.fc(x)


def load_split(train: bool):
    data = torchvision.datasets.CIFAR10(str(ROOT / "data"), train=train, download=True)
    x = torch.as_tensor(data.data).float().div(255).permute(0, 3, 1, 2)
    mean = torch.tensor((0.4914, 0.4822, 0.4465)).view(1, -1, 1, 1)
    std = torch.tensor((0.2470, 0.2435, 0.2616)).view(1, -1, 1, 1)
    return ((x - mean) / std).to(DEVICE), torch.as_tensor(data.targets).to(DEVICE)


@dataclass
class Problem:
    seed: int
    x_train: torch.Tensor
    y_train: torch.Tensor
    x_test: torch.Tensor
    y_test: torch.Tensor
    network: nn.Module
    w0: dict


_DATA = {}


def make_problem(seed: int = 2001, synthetic: bool = False) -> Problem:
    """synthetic=True: random tensors of CIFAR-10's shapes, for step timing only (no accuracy, no download)."""
    key = "synthetic" if synthetic else "cifar10"
    if key not in _DATA:
        if synthetic:
            g = torch.Generator().manual_seed(0)
            n_train = 50_000 - 50_000 // 12 - 1
            _DATA[key] = (torch.randn(n_train, 3, 32, 32, generator=g).to(DEVICE), torch.randint(0, 10, (n_train,), generator=g).to(DEVICE),
                          torch.randn(10_000, 3, 32, 32, generator=g).to(DEVICE), torch.randint(0, 10, (10_000,), generator=g).to(DEVICE))
        else:
            x_train, y_train = load_split(True)
            x_train, y_train = x_train[: -len(y_train) // 12], y_train[: -len(y_train) // 12]   # as in the notebook
            _DATA[key] = (x_train, y_train, *load_split(False))
    torch.manual_seed(seed)
    network = SmallCNN().to(DEVICE)
    w0 = {name: p.detach().clone() for name, p in network.named_parameters()}
    return Problem(seed, *_DATA[key], network, w0)


@torch.no_grad()
def test_accuracy(prob: Problem, forward) -> float:
    correct = sum((forward(prob.x_test[i:i + 2000]).argmax(-1) == prob.y_test[i:i + 2000]).sum()
                  for i in range(0, len(prob.y_test), 2000))
    return 100 * correct.item() / len(prob.y_test)


class Batches:
    """The notebook's data order: a seeded device generator, reshuffled each epoch."""

    def __init__(self, prob: Problem):
        self.n = len(prob.y_train)
        self.gen = torch.Generator(device=DEVICE).manual_seed(prob.seed)
        self.order, self.used = torch.empty(0, dtype=torch.long, device=DEVICE), 0

    def next(self) -> torch.Tensor:
        if self.used + BATCH_SIZE > len(self.order):
            self.order, self.used = torch.randperm(self.n, generator=self.gen, device=DEVICE), 0
        idx = self.order[self.used:self.used + BATCH_SIZE]
        self.used += BATCH_SIZE
        return idx


# ----------------------------------------------------------------------------------------------- trainers

class AdamTrainer:
    """Adam on the CNN's weights (notebook section 1)."""

    name = "adam"

    def __init__(self, prob: Problem, graph: bool = False):
        self.prob = prob
        self.params = list(prob.network.parameters())
        self.opt = torch.optim.Adam(self.params, lr=ADAM_LR, capturable=graph)
        self.graph = _Graph(self, prob) if graph else None

    def loss(self, x, y):
        return F.cross_entropy(self.prob.network(x), y)

    def step(self, idx):
        if self.graph is not None:
            return self.graph.replay(idx)
        p = self.prob
        loss = self.loss(p.x_train[idx], p.y_train[idx])
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        self.opt.step()

    def after_step(self, step):
        pass

    def eval_forward(self):
        return self.prob.network

    def state(self):
        return self.params


class LatentTrainer:
    """Adam on Theta latents (notebook section 3).

    impl="reference": the notebook's decode(): pipeline.model.decode -> .cpu() -> to_state_dict -> .to(device).
    impl="fast": LatentDecoder (cached conditioning, device-side detokenisation).
    amp: None, "float16" or "bfloat16": half-precision decoder matmuls (weights cast once; autocast=True uses
         torch.autocast instead, which re-casts the frozen weights every step).
    graph: capture the whole step (decode, CNN, backward, Adam) as one CUDA/HIP graph.
    """

    def __init__(self, prob: Problem, pipe, backbone: str, impl: str = "reference", amp: str | None = None,
                 graph: bool = False, autocast: bool = False, compile: bool = False):
        from theta.windowing import Window, to_state_dict

        self.prob, self.pipe, self.impl, self.amp = prob, pipe, impl, amp
        self.name = (f"latent-{impl}" + (f"-{'autocast-' if autocast else ''}{amp}" if amp else "")
                     + ("-compile" if compile else "") + ("-graph" if graph else ""))
        model = pipe.model
        state_dict = {name: value.cpu() for name, value in prob.w0.items()}
        window = pipe.prepare_state(state_dict)[0]
        n = int(window.mask.any(dim=-1).sum())
        window = Window(window.tokens[:n], window.mask[:n], window.pos[:n], {k: v[:n] for k, v in window.signals.items()})
        self.n_tokens = n
        positions = window.pos[None].to(DEVICE)
        signals = {k: v[None].to(DEVICE) for k, v in window.signals.items()}
        with torch.no_grad():
            z0 = model.encode([window.tokens], [window.pos], signals=[window.signals])[0].to(DEVICE)
        self.graph_mode = graph

        if impl == "reference":
            def decode(z):
                with self._ac():
                    tokens = model.decode(z[None], positions, signals=signals)[0].cpu()
                weights = to_state_dict([Window(tokens, window.mask, window.pos)], state_dict, pipe.tokenizer)
                return {name: value.to(DEVICE) for name, value in weights.items()}
        elif impl == "fast":
            from .fastdecode import LatentDecoder

            half = getattr(torch, amp) if amp and not autocast else None
            self.decoder = LatentDecoder(model, [window], state_dict, pipe.tokenizer, DEVICE, compute_dtype=half)
            if compile:     # Inductor fuses the norm/modulation/residual elementwise chains around the GEMMs
                self.decoder.tokens = torch.compile(self.decoder.tokens, fullgraph=True, dynamic=False)

            def decode(z):
                with (self._ac() if autocast else nullcontext()):
                    tokens = self.decoder.tokens(z[None])
                return self.decoder.weights(tokens.float())
        else:
            raise ValueError(impl)
        self.decode = decode

        lr = {"theta-3B": 0.02}.get(backbone, 0.03)
        self.radius = z0.shape[-1] ** 0.5
        self.z = nn.Parameter(self.shell(z0))
        with torch.no_grad():
            self.base = {name: prob.w0[name] - value for name, value in decode(self.shell(z0)).items()}
        self.opt = torch.optim.Adam([self.z], lr=lr, capturable=graph)
        self.graph = _Graph(self, prob) if graph else None

    def _ac(self):
        if not self.amp:
            return nullcontext()
        # graph capture needs the autocast weight-cast cache off
        return torch.autocast(DEVICE, dtype=getattr(torch, self.amp), cache_enabled=not self.graph_mode)

    def shell(self, z):
        return self.radius * F.normalize(z, dim=-1)

    def weights(self):
        return {name: self.base[name] + value for name, value in self.decode(self.shell(self.z)).items()}

    def loss(self, x, y):
        return F.cross_entropy(functional_call(self.prob.network, self.weights(), (x,)), y)

    def step(self, idx):
        if self.graph is not None:
            return self.graph.replay(idx)
        p = self.prob
        loss = self.loss(p.x_train[idx], p.y_train[idx])
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        self.opt.step()

    def after_step(self, step):
        if step <= SHELL_STEPS:
            with torch.no_grad():
                self.z.copy_(self.shell(self.z))

    def eval_forward(self):
        if self.impl == "reference":       # the notebook decodes once per 2,000-image test chunk
            return lambda x: functional_call(self.prob.network, self.weights(), (x,))
        with torch.no_grad():
            w = self.weights()
        return lambda x: functional_call(self.prob.network, w, (x,))

    def state(self):
        return [self.z]


class _Graph:
    """Whole-step graph capture: loss, backward and the optimizer step replay as one graph.

    Warm-up iterations are needed before capture; the trainable state and optimizer moments are
    snapshotted before and restored after, so the run starts from exactly the same point.
    """

    def __init__(self, trainer, prob: Problem):
        self.t = trainer
        self.x = torch.empty(BATCH_SIZE, *prob.x_train.shape[1:], device=DEVICE)
        self.y = torch.empty(BATCH_SIZE, dtype=prob.y_train.dtype, device=DEVICE)
        self.x.copy_(prob.x_train[:BATCH_SIZE])
        self.y.copy_(prob.y_train[:BATCH_SIZE])
        saved = [p.detach().clone() for p in trainer.state()]
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for _ in range(3):
                trainer.opt.zero_grad(set_to_none=True)
                trainer.loss(self.x, self.y).backward()
                trainer.opt.step()
        torch.cuda.current_stream().wait_stream(s)
        self.g = torch.cuda.CUDAGraph()
        trainer.opt.zero_grad(set_to_none=True)
        with torch.cuda.graph(self.g):
            self.loss = trainer.loss(self.x, self.y)
            self.loss.backward()
            trainer.opt.step()
        with torch.no_grad():
            for p, v in zip(trainer.state(), saved):
                p.copy_(v)
            for st in trainer.opt.state.values():
                for v in st.values():
                    if torch.is_tensor(v):
                        v.zero_()

    def replay(self, idx):
        p = self.t.prob
        self.x.copy_(p.x_train[idx])
        self.y.copy_(p.y_train[idx])
        self.g.replay()


# ----------------------------------------------------------------------------------------------- driver

@dataclass
class RunResult:
    name: str
    seed: int
    steps: int
    reached: bool
    train_s: float
    eval_s: float
    setup_s: float
    curve: list = field(default_factory=list)


def run_to_target(trainer, prob: Problem, setup_s: float = 0.0, max_steps: int = MAX_STEPS) -> RunResult:
    """The notebook's train(): evaluate every EVAL_EVERY steps, stop at TARGET. Times train and eval separately."""
    batches = Batches(prob)
    curve, train_s, eval_s = [], 0.0, 0.0
    sync()
    t = time.perf_counter()
    for step in range(1, max_steps + 1):
        trainer.step(batches.next())
        trainer.after_step(step)
        if step % EVAL_EVERY == 0:
            sync()
            t1 = time.perf_counter()
            train_s += t1 - t
            curve.append(test_accuracy(prob, trainer.eval_forward()))
            t = time.perf_counter()
            eval_s += t - t1
            if curve[-1] >= TARGET:
                return RunResult(trainer.name, prob.seed, step, True, train_s, eval_s, setup_s, curve)
    sync()
    train_s += time.perf_counter() - t
    return RunResult(trainer.name, prob.seed, max_steps, False, train_s, eval_s, setup_s, curve)
