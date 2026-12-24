"""Shared code of the two dual-learning workers (our code). Runs under each codebase's own Python 3.7 venv in dual.Dockerfile.

  serve      JSON-lines requests on stdin, one reply per line on stdout (the codebases' own prints go to stderr)
  weighted_step, movement, save_state: the per-model Adam step on reward-weighted losses, the movement log, checkpoints
  python dual_common.py compare --a DIR --b DIR --label L   resume-test comparison of two dual runs (slt venv)
"""
import argparse
import hashlib
import json
import os
import sys
import time
import traceback

import torch


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def serve(handlers):
    replies = os.fdopen(os.dup(1), "w", buffering=1)
    os.dup2(2, 1)  # anything printed by slt or PT goes to stderr, never into the reply stream
    for line in sys.stdin:
        request = json.loads(line)
        started = time.time()
        try:
            reply = {"ok": True, **(handlers[request["cmd"]](**request.get("args", {})) or {})}
        except Exception:  # the coordinator decides what to do with a failed request
            reply = {"ok": False, "error": traceback.format_exc()[-4000:]}
        reply["seconds"] = round(time.time() - started, 3)
        replies.write(json.dumps(reply) + "\n")
        if request["cmd"] == "quit":
            return


def check_finite(values, what):
    assert all(v == v and abs(v) != float("inf") for v in values), "non-finite {}: {}".format(what, values)


def weighted_step(model, optimizer, losses, weights, clip=None):
    """One update of the codebase's own kind (backward, its gradient clipper if configured, Adam step) on sum(w_k * loss_k).

    The weights are constants from the coordinator (dual-reward-detach). Returns the objective and the mean absolute
    parameter change of this step (movement log, recorded before any run).
    """
    assert losses is not None and len(weights) == losses.numel(), (len(weights), None if losses is None else losses.numel())
    params = [p for p in model.parameters() if p.requires_grad]
    before = [p.detach().clone() for p in params]
    objective = (losses * torch.tensor(weights, dtype=losses.dtype, device=losses.device)).sum()
    optimizer.zero_grad()
    objective.backward()
    if clip is not None:
        clip(params=model.parameters())
    optimizer.step()
    optimizer.zero_grad()
    changed = sum(float((p.detach() - b).abs().sum()) for p, b in zip(params, before))
    return {"objective": float(objective), "mean_abs_update": changed / sum(b.numel() for b in before)}


def snapshot(model):
    return {k: p.detach().cpu().clone() for k, p in model.named_parameters()}


def movement(model, initial, optimizer):
    """Distance of the current parameters from the pretrained ones (logged after every round)."""
    sq_delta, sq_init, max_abs, relative = 0.0, 0.0, 0.0, []
    for name, p in model.named_parameters():
        delta = p.detach().cpu().double() - initial[name].double()
        norm = float(initial[name].double().norm())
        sq_delta += float((delta ** 2).sum())
        sq_init += norm ** 2
        max_abs = max(max_abs, float(delta.abs().max()) if delta.numel() else 0.0)
        relative.append((float(delta.norm()) / norm if norm else 0.0, name))
    return {"l2_delta": sq_delta ** 0.5, "rel_l2_delta": (sq_delta / sq_init) ** 0.5 if sq_init else 0.0,
            "max_abs_delta": max_abs, "top3_relative": [[n, r] for r, n in sorted(relative, reverse=True)[:3]],
            "lr": [g["lr"] for g in optimizer.param_groups]}


def save_state(path, model, optimizer):
    state = {"model_state": model.state_dict(), "optimizer_state": optimizer.state_dict(), "torch_rng": torch.get_rng_state(),
             "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}
    torch.save(state, path + ".tmp")
    os.replace(path + ".tmp", path)
    return {"path": path, "bytes": os.path.getsize(path), "sha256": sha256(path)}


def load_state(path, model, optimizer, lr, resume):
    """Pretrained checkpoint: model and Adam moments, lr set to the dual value (dual-optimizer-state). Resume: all, plus RNG."""
    state = torch.load(path, map_location="cpu")
    model.load_state_dict(state["model_state"])
    model.cuda()  # before the optimizer state is loaded, so its moments land on the parameters' device
    optimizer.load_state_dict(state["optimizer_state"])
    for group in optimizer.param_groups:
        group["lr"] = lr
    if resume:
        torch.set_rng_state(state["torch_rng"])
        if state["cuda_rng"] is not None:
            torch.cuda.set_rng_state_all(state["cuda_rng"])


def compare(args):
    """Resume test: both models' parameters and Adam moments within the declared tolerances; everything else exact."""
    sys.path.insert(0, "/opt")
    from slt_tools import MAX_ABS, MAX_REL_L2, close  # the declared tolerances (run_contracts.resume_test)
    report = {"label": args.label, "tolerances": {"max_abs": MAX_ABS, "max_rel_l2": MAX_REL_L2}, "exact": {}, "float": {}}
    coord = [json.load(open(os.path.join(d, "latest", "coordinator.json"))) for d in (args.a, args.b)]
    for key in ("step", "round", "position", "round_ids", "rng", "best", "stale_rounds", "history"):
        report["exact"]["coordinator." + key] = coord[0].get(key) == coord[1].get(key)
    batches = [open(os.path.join(d, "batches.tsv")).read() for d in (args.a, args.b)]
    report["exact"]["batches"] = batches[0] == batches[1] and bool(batches[0])
    worst = {"max_abs": 0.0, "rel_l2": 0.0}
    failing = []
    for model in ("p2t", "t2p"):
        a, b = [torch.load(os.path.join(d, "latest", model + ".ckpt"), map_location="cpu") for d in (args.a, args.b)]
        report["exact"][model + ".torch_rng"] = bool(torch.equal(a["torch_rng"], b["torch_rng"]))
        report["exact"][model + ".cuda_rng"] = (a["cuda_rng"] is None and b["cuda_rng"] is None) or all(
            torch.equal(x, y) for x, y in zip(a["cuda_rng"], b["cuda_rng"]))
        pairs = [("model/" + k, a["model_state"][k], b["model_state"][k]) for k in a["model_state"]]
        # PyTorch 1.3/1.4 key Adam state by id(param), which differs between processes: pair tensors by parameter order
        # (the lines of slt_tools.compare; group settings and the step stay exact checks here, as in this compare before)
        groups = [[{k: v for k, v in g.items() if k != "params"} for g in x["optimizer_state"]["param_groups"]] for x in (a, b)]
        order = [[p for g in x["optimizer_state"]["param_groups"] for p in g["params"]] for x in (a, b)]
        report["exact"][model + ".optimizer_layout"] = groups[0] == groups[1] and len(order[0]) == len(order[1]) and all(
            (pa in a["optimizer_state"]["state"]) == (pb in b["optimizer_state"]["state"]) for pa, pb in zip(*order))
        for index, (pa, pb) in enumerate(zip(*order)):
            if pa not in a["optimizer_state"]["state"] or pb not in b["optimizer_state"]["state"]:
                continue  # no gradient, so no Adam state (presence is checked in optimizer_layout)
            state, other = a["optimizer_state"]["state"][pa], b["optimizer_state"]["state"][pb]
            for k, v in state.items():
                if torch.is_tensor(v):
                    pairs.append(("adam/{}/{}".format(index, k), v, other[k]))
                else:
                    report["exact"]["{}.adam/{}/{}".format(model, index, k)] = v == other[k]
        for name, x, y in pairs:
            ok, max_abs, rel = close(x, y)
            worst["max_abs"], worst["rel_l2"] = max(worst["max_abs"], max_abs), max(worst["rel_l2"], rel)
            if not ok:
                failing.append([model + "." + name, max_abs, rel])
        report["float"][model + ".tensors"] = len(pairs)
    report["float"].update({"worst": worst, "failing": failing[:20]})
    report["passed"] = bool(all(report["exact"].values()) and not failing)
    print(json.dumps(report), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["compare"])
    parser.add_argument("--a", required=True)
    parser.add_argument("--b", required=True)
    parser.add_argument("--label", required=True)
    compare(parser.parse_args())
