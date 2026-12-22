"""Plant one known bug at a time in real architectures and see whether silentbug names it.

    python mutate.py --models clean.jsonl --out mutate.jsonl

Uses every model that survived clean.py. For each model and each of nine bugs, the training
loop is broken in one place, and silentbug must report the right *kind* of bug and, where the
bug has a line, the right *line* (marked `# PLANTED` below).

A planted bug only counts if it is real and silent: the loop must still run, and for the
gradient bugs a run without silentbug must show that some parameters stopped learning.
Otherwise the pair is recorded as "not applicable" (for example eval mode on a model
that has no dropout or batch norm).
"""

from __future__ import annotations

import argparse
import copy
import inspect
import json
import random

import torch
import torch.nn as nn
import torch.nn.functional as F
import zoo
from clean import grad_truth, isolated

import silentbug

LINES = {}
for _i, _l in enumerate(inspect.getsource(inspect.getmodule(inspect.currentframe())).splitlines(), 1):
    if "# PLANTED:" in _l and "_l" not in _l:
        LINES[_l.split("# PLANTED:")[1].strip()] = _i


def detach_hook(module, args, out):
    return out.detach()  # PLANTED: detach


def round_hook(module, args, out):
    return out.round()  # PLANTED: round


def under_no_grad(forward):
    def wrapped(*a, **k):
        with torch.no_grad():
            return forward(*a, **k)  # PLANTED: no_grad
    return wrapped


def middle_module(model, forward, rng):
    """A random layer that runs, returns one float tensor, and has trainable parameters."""
    ran, handles = [], []
    for name, m in model.named_modules():
        if name and any(True for _ in m.parameters(recurse=False)):
            handles.append(m.register_forward_hook(
                lambda mod, a, o, name=name: ran.append(name) if isinstance(o, torch.Tensor) and o.requires_grad else None))
    forward(model)
    for h in handles:
        h.remove()
    if not ran:
        raise LookupError("no suitable layer")
    return rng.choice(sorted(set(ran)))


GRADIENT = {"detach": "dead-param", "no_grad": "dead-param", "round": "zero-grad"}
LOOP = {
    "broadcast": "broadcast", "double_softmax": "double-activation", "eval_mode": "eval-mode",
    "no_zero_grad": "grad-not-cleared", "missing_from_optimizer": "not-in-optimizer", "stale_optimizer": "stale-optimizer",
}
EXPECT = GRADIENT | LOOP


def plant(model, forward, bug, rng):
    """Break the model. Returns the layer that was touched, if any."""
    if bug in GRADIENT:
        name = middle_module(model, forward, rng)
        m = model.get_submodule(name)
        if bug == "detach":
            m.register_forward_hook(detach_hook)
        elif bug == "round":
            m.register_forward_hook(round_hook)
        else:
            m.forward = under_no_grad(m.forward)
        return name
    return None


def loop(model, forward, bug, rng, steps=3):
    params = list(model.parameters())
    hidden, tied = [], False
    if bug == "missing_from_optimizer":
        truth = grad_truth(copy.deepcopy(model), forward)
        layers = [n for n, m in model.named_modules() if n and list(m.parameters(recurse=False))
                  and all(truth.get(f"{n}.{k}") == "ok" for k, _ in m.named_parameters(recurse=False))]
        layer = model.get_submodule(rng.choice(layers))
        hidden = [id(p) for p in layer.parameters(recurse=False)]
        params = [p for p in params if id(p) not in hidden]
    opt = torch.optim.AdamW(params, lr=1e-3)
    if bug == "stale_optimizer":
        name, last = [(n, m) for n, m in model.named_modules() if isinstance(m, nn.Linear)][-1]
        tied = sum(p is last.weight for m in model.modules() for p in m.parameters(recurse=False)) > 1
        fresh = nn.Linear(last.in_features, last.out_features, bias=last.bias is not None)
        parent, _, leaf = name.rpartition(".")
        setattr(model.get_submodule(parent), leaf, fresh)
    if bug == "eval_mode":
        model.eval()
    with silentbug.check() as rep:
        for _ in range(steps):
            out, y = forward(model)
            if bug == "broadcast":
                loss = ((out[:, :1] - y.float()) ** 2).mean()  # PLANTED: broadcast
            elif bug == "double_softmax":
                loss = F.cross_entropy(out.softmax(-1), y)  # PLANTED: double_softmax
            else:
                loss = F.cross_entropy(out, y)
            if bug != "no_zero_grad":
                opt.zero_grad()
            loss.backward()
            opt.step()
    return rep, tied


def matters(model, bug) -> bool:
    if bug == "eval_mode":
        return any(isinstance(m, nn.modules.batchnorm._BatchNorm) or isinstance(m, nn.modules.dropout._DropoutNd) and m.p > 0
                   for m in model.modules())
    return True


def try_one(name, bug, seed, queue):
    torch.set_num_threads(1)
    rng = random.Random(f"{name}/{bug}/{seed}")
    row = {"model": name, "bug": bug}
    try:
        model, forward = zoo.build(name)
        before = grad_truth(copy.deepcopy(model), forward, 3) if bug in GRADIENT else {}
        if not matters(model, bug):
            raise LookupError("no layer behaves differently")
        row["layer"] = plant(model, forward, bug, rng)
        lost = []
        if bug in GRADIENT:
            after = grad_truth(copy.deepcopy(model), forward, 3)
            lost = [n for n in before if before[n] == "ok" and after[n] != "ok"]
            if not lost:
                raise LookupError("the planted bug changes no gradient")
        rep, tied = loop(model, forward, bug, rng)
    except Exception as e:  # not silent, or not a bug for this model
        queue.put(row | {"status": "not applicable", "reason": f"{type(e).__name__}: {str(e)[:150]}"})
        return
    kinds = {EXPECT[bug]} | ({"dead-param", "zero-grad"} if bug in GRADIENT else set())
    if tied:
        # The old output layer shared its weight with the embedding, which is still in use, so nothing in
        # the optimizer is stale. The bug is that the new layer was never given to it.
        kinds, row["tied"] = {"not-in-optimizer"}, True
    hits = [f for f in rep.bugs if f.kind in kinds]
    line = LINES.get(bug)
    if line:
        def points_there(f):
            return any(w is not None and w.file.endswith("mutate.py") and w.line == line for w in (f.where, f.caller))
        located = [f for f in hits if points_there(f)]
    else:
        located = hits
    if bug in GRADIENT:  # must also name the parameters that stopped learning
        named = {p for f in rep.findings if f.kind in kinds for p in f.params}
        row["lost"], row["lost_named"] = len(lost), sum(p in named for p in lost)
    queue.put(row | {"status": "ok", "found": bool(hits), "right_line": bool(located),
                     "reported": sorted({f.kind for f in rep.bugs})})


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="clean.jsonl")
    ap.add_argument("--out", default="mutate.jsonl")
    ap.add_argument("--bug", choices=list(EXPECT), help="plant only this one")
    ap.add_argument("--every", type=int, default=1, help="use every n-th model")
    a = ap.parse_args()
    import timm  # noqa: F401
    from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification  # noqa: F401

    names = [r["model"] for r in map(json.loads, open(a.models)) if r["status"] == "ok"][:: a.every]
    with open(a.out, "w") as f:
        for name in names:
            for bug in [a.bug] if a.bug else EXPECT:
                row = isolated(try_one, (name, bug, 0))
                f.write(json.dumps(row) + "\n")
                f.flush()
                if row["status"] == "ok" and not row["right_line"]:
                    print("MISS", row, flush=True)
            print("done", name, flush=True)


if __name__ == "__main__":
    main()
