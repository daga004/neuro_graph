# cdnet_runner.py — shared training/eval engine for CDnet2014 experiments.
#
# REPRODUCIBILITY CONTRACT: this file is the STABLE engine. Per-experiment scripts
# (experiments/<step>/<step>.py) define their OWN configs and call sweep(). Never
# edit configs here — each experiment is a self-contained, git-tracked file so any
# past run replicates exactly by re-running its script. See CLAUDE.md rule.
#
# Public API: run(cfg, data, steps, width, seed, device), sweep(configs, args),
# add_common_args(ap), parse_args().
import argparse
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import torch
import torch.nn.functional as F
from models import TinySegNet, count_params
from phaseconv import PhaseConv2d
from cdnet import load_scene, f_measure_masked
from sparse_update import SparseNeuronUpdater


def masked_bce(logits, y, v):
    loss = F.binary_cross_entropy_with_logits(logits, y, reduction="none")
    return (loss * v).sum() / (v.sum() + 1e-6)


def _set_roots(net, r):
    for m in net.modules():
        if isinstance(m, PhaseConv2d):
            m.n_roots = r


def _anneal_r(step, steps, target, r0=256):
    # geometric decay r0 -> target over training; hard-locks to target at the end
    if steps <= 1:
        return target
    frac = step / (steps - 1)
    r = round(r0 * (target / r0) ** frac)
    return max(target, r)


def _eval(net, x, y, v, device, bs=32):
    net.eval()
    tot, n = 0.0, 0
    with torch.no_grad():
        for i in range(0, x.shape[0], bs):
            xb = x[i:i + bs].to(device)
            logits = net(xb).cpu()
            tot += f_measure_masked(logits, y[i:i + bs], v[i:i + bs]) * xb.shape[0]
            n += xb.shape[0]
    return tot / n


def run(cfg, data, steps, width, seed, device):
    cfg = dict(cfg)
    anneal_to = cfg.pop("anneal_to", 0)          # 0 = no annealing; else target R
    lr = cfg.pop("lr", 3e-3)
    sparse_k = cfg.pop("sparse_k", 0)            # 0 = full update (all neurons)
    sparse_policy = cfg.pop("sparse_policy", "roundrobin")
    sparse_pool = cfg.pop("sparse_pool", 0)      # sampgreedy candidate-pool size
    xt, yt, vt = data["train"]
    xe, ye, ve = data["test"]
    # Determinism: bit-reproducibility per (seed, config). cudnn conv backward uses
    # atomics by default (~1pp run-to-run drift) — fatal when comparing sub-1pp
    # policy gaps and for the reproducibility mandate. deterministic algos only.
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.use_deterministic_algorithms(True, warn_only=True)
    net = TinySegNet(width=width, **cfg).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    updater = SparseNeuronUpdater(net, sparse_k, sparse_policy, sparse_pool) if sparse_k else None
    n = xt.shape[0]
    for s in range(steps):
        if anneal_to:
            _set_roots(net, _anneal_r(s, steps, anneal_to))
        net.train()
        idx = torch.randint(0, n, (16,))
        xb, yb, vb = xt[idx].to(device), yt[idx].to(device), vt[idx].to(device)
        logits = net(xb)
        loss = masked_bce(logits, yb, vb)
        opt.zero_grad(); loss.backward()
        if updater is not None:
            updater.step(opt)      # select k neurons, step, revert the rest
        else:
            opt.step()
        if s % max(1, steps // 5) == 0 or s == steps - 1:
            print(f"    step {s:4d}  loss {loss.item():.4f}", flush=True)
    f = _eval(net, xe, ye, ve, device)
    return f, count_params(net)


def add_common_args(ap):
    ap.add_argument("--scene", required=True)
    ap.add_argument("--steps", type=int, default=600)
    ap.add_argument("--width", type=int, default=16)
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--train-n", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--seeds", type=int, default=1, help="run seeds 0..N-1, aggregate")
    ap.add_argument("--device", default=None, help="cuda|cpu|mps (default: auto)")
    return ap


def parse_args():
    return add_common_args(argparse.ArgumentParser()).parse_args()


def sweep(configs, args):
    """Run a list of (name, cfg) configs over seeds; print per-seed F + summary.
    configs is owned by the per-experiment script (reproducibility contract)."""
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    print(f"device={device} scene={args.scene} seeds={args.seeds}", flush=True)
    seeds = list(range(args.seeds)) if args.seeds > 1 else [args.seed]
    acc = {name: [] for name, _ in configs}
    params = {}
    for sd in seeds:
        data = load_scene(args.scene, size=(args.size, args.size),
                          train_n=args.train_n, seed=sd)
        if sd == seeds[0]:
            print(f"loaded {data['meta']}", flush=True)
        for name, cfg in configs:
            f, p = run(cfg, data, args.steps, args.width, sd, device)
            acc[name].append(f); params[name] = p
            print(f"  seed{sd} {name}  F={f:.4f}", flush=True)
    base_mean = sum(acc[configs[0][0]]) / len(seeds)
    print("=== SUMMARY (mean over seeds) ===", flush=True)
    for name, _ in configs:
        fs = acc[name]; m = sum(fs) / len(fs)
        sd = (sum((x - m) ** 2 for x in fs) / len(fs)) ** 0.5
        d = "" if name == configs[0][0] else f"  dF={m-base_mean:+.4f}"
        print(f"{name}  F={m:.4f}+/-{sd:.4f}  params={params[name]}{d}", flush=True)
