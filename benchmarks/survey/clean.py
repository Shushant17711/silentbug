"""False-alarm survey: train real, unmodified architectures under silentbug.

    python clean.py --out clean.jsonl [--only timm]

Each model trains for 2 steps with cross-entropy and AdamW. Every BUG-level finding is then
checked against ground truth from plain PyTorch, without silentbug:

* a parameter reported as never getting a gradient, or only zeros, is *confirmed* if a separate
  run without silentbug shows its .grad is None (or all zeros) after backward
* anything else reported on an unmodified model counts as a false alarm
"""

from __future__ import annotations

import argparse
import copy
import importlib
import json
import multiprocessing as mp
import time

import torch
import torch.nn.functional as F
import zoo

import silentbug


def grad_truth(model, forward, steps=2):
    """name -> 'none' | 'zero' | 'ok', measured without silentbug, over the same number of steps."""
    torch.manual_seed(1)  # same dropout and expert routing as watch()
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    seen = {n: "none" for n, p in model.named_parameters() if p.requires_grad}
    for _ in range(steps):
        out, y = forward(model)
        opt.zero_grad()
        F.cross_entropy(out, y).backward()
        for n, p in model.named_parameters():
            if n in seen and p.grad is not None:
                seen[n] = "ok" if seen[n] == "ok" or bool(p.grad.ne(0).any()) else "zero"
        opt.step()
    return seen


def watch(package, model, forward, truth) -> dict:
    """Train under `package`.check() and compare every finding with the ground truth."""
    torch.manual_seed(1)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
    with package.check() as rep:
        for _ in range(2):
            out, y = forward(model)
            loss = F.cross_entropy(out, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
    findings = []
    for f in rep.findings:
        want = {"dead-param": "none", "zero-grad": "zero"}.get(f.kind)
        ok = want is not None and bool(f.params) and all(truth.get(p) == want for p in f.params)
        findings.append({"kind": f.kind, "level": f.level, "confirmed": ok, "title": f.title, "n_params": len(f.params),
                         "params": f.params[:6], "where": f.where.short().split("site-packages/")[-1] if f.where else None})
    reported = {p for f in rep.findings if f.kind in ("dead-param", "zero-grad") for p in f.params}
    return {"findings": findings, "missed_dead_params": [n for n, v in truth.items() if v != "ok" and n not in reported]}


def survey_one(name: str, compare_with: str | None, queue) -> None:
    torch.set_num_threads(1)
    row = {"model": name}
    try:
        model, forward = zoo.build(name)
        truth = grad_truth(copy.deepcopy(model), forward)
        if not any(v == "ok" for v in truth.values()):
            raise RuntimeError("no parameter gets a gradient")
    except Exception as e:
        queue.put(row | {"status": "skipped", "reason": f"{type(e).__name__}: {str(e)[:120]}"})
        return
    row["params"] = sum(p.numel() for p in model.parameters())
    try:
        if compare_with:
            row["compared"] = watch(importlib.import_module(compare_with), copy.deepcopy(model), forward, truth)
        row |= watch(silentbug, model, forward, truth)
    except Exception as e:
        queue.put(row | {"status": "crashed", "reason": f"{type(e).__name__}: {str(e)[:300]}"})
        return
    queue.put(row | {"status": "ok"})


def isolated(target, args, timeout=120) -> dict:
    """One process per model: one bad import or crash cannot spoil the rest."""
    ctx = mp.get_context("fork")
    q = ctx.Queue()
    p = ctx.Process(target=target, args=(*args, q))
    p.start()
    end = time.time() + timeout
    while time.time() < end:
        try:
            row = q.get(timeout=1)
            p.join(5)
            return row
        except Exception:
            if not p.is_alive() and q.empty():
                return {"model": args[0], "status": "skipped", "reason": f"process exited with {p.exitcode}"}
    p.kill()
    return {"model": args[0], "status": "skipped", "reason": "timeout"}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="clean.jsonl")
    ap.add_argument("--only", default="")
    ap.add_argument("--held-out", action="store_true", help="use the model heads kept back until the end")
    ap.add_argument("--compare-with", metavar="PACKAGE", help="also run another importable silentbug version")
    a = ap.parse_args()
    import timm  # noqa: F401  import the big libraries once; every worker is forked from here
    from transformers import AutoModelForCausalLM, AutoModelForSequenceClassification  # noqa: F401

    pool = zoo.held_out_names() if a.held_out else zoo.hf_names() + zoo.timm_names()
    names = [n for n in pool if n.startswith(a.only)]
    print(len(names), "candidates", flush=True)
    with open(a.out, "w") as f:
        for n in names:
            row = isolated(survey_one, (n, a.compare_with))
            f.write(json.dumps(row) + "\n")
            f.flush()
            bad = [x["kind"] for x in row.get("findings", []) if not x["confirmed"]]
            print(row["status"], n, row.get("reason", ""), "UNCONFIRMED " + str(bad) if bad else "", flush=True)


if __name__ == "__main__":
    main()
