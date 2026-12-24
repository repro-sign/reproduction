"""T2P worker of the dual-learning stage (our code): pinned Progressive Transformers (ff8b28c, patches/02) under its own
Python 3.7 / torch 1.3, with the SignNet II triplet distance of pt_triplet.py.

Started by dual_learning.py with cwd /pt and /envs/pt/bin/python; answers JSON-lines requests (dual_common.serve).
Nothing in PT is modified: model, batches, optimizer, clipper, free-running decoding and dev validation are PT's own.
Inside dual learning T2P's loss is the triplet term alone (dual-bw-loss-terms), per sample, with one negative per sample
(another sample of the mini-batch, drawn from a generator the coordinator seeds per step) shared by that sample's candidates.
"""
import os
import sys

sys.path.insert(0, "/opt")

import numpy as np
import torch
from torchtext import data as tt

import dual_common as common
from batch import Batch
from builders import build_gradient_clipper, build_optimizer
from constants import PAD_TOKEN, TARGET_PAD
from data import load_data
from helpers import load_config, set_seed
from loss import RegLoss
from model import build_model
from prediction import validate_on_data
from pt_triplet import path_cost

S = {}


def init(config, checkpoint, checkpoint_sha256, lr, seed, margin, resume=None, deterministic=False):
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = deterministic, False  # resume test only
    cfg = load_config(config)
    set_seed(seed)
    train, dev, _, src_vocab, trg_vocab = load_data(cfg=cfg)
    model = build_model(cfg, src_vocab=src_vocab, trg_vocab=trg_vocab)  # load_state_dict below fails if the vocabulary size differs
    tc = cfg["training"]
    optimizer = build_optimizer(config=tc, parameters=model.parameters())
    if resume:
        common.load_state(resume, model, optimizer, lr, resume=True)
    else:
        assert common.sha256(checkpoint) == checkpoint_sha256, checkpoint
        common.load_state(checkpoint, model, optimizer, lr, resume=False)
    initial = torch.load(checkpoint, map_location="cpu")["model_state"]
    assert not model.just_count_in and not model.gaussian_noise and model.future_prediction == 0
    S.update(cfg=cfg, model=model, optimizer=optimizer, clip=build_gradient_clipper(config=tc), margin=margin,
             fields=dict(train.fields), train={e.file_paths: e for e in train.examples}, dev=dev,
             pad=src_vocab.stoi[PAD_TOKEN], loss=RegLoss(cfg=cfg, target_pad=TARGET_PAD),
             initial={k: initial[k].clone() for k, _ in model.named_parameters()}, pending=None)
    return {"train_ids": sorted(S["train"]), "dev_sentences": len(dev), "params": sum(p.numel() for p in model.parameters()),
            "vocab": len(src_vocab), "lr": [g["lr"] for g in optimizer.param_groups]}


def batch(ids, texts=None):
    examples = []
    for k, i in enumerate(ids):
        ex = tt.Example()
        for name in S["fields"]:
            setattr(ex, name, getattr(S["train"][i], name))
        if texts is not None:  # P2T's candidate read with PT's own field and vocabulary (dual-text-conversion)
            ex.src = S["fields"]["src"].preprocess(texts[k])
        examples.append(ex)
    return Batch(torch_batch=tt.Batch(examples, S["dev"], device=None), pad_index=S["pad"], model=S["model"])


def teacher_forced(b):
    skel_out, _ = S["model"](src=b.src, trg_input=b.trg_input, src_mask=b.src_mask, src_lengths=b.src_lengths,
                             trg_mask=b.trg_mask)
    return skel_out


def triplet_terms(skel_out, trg, owners, seed):
    """Eq. 14 per row: max(0, d(B, T) - d(B, S) + margin), d as in pt_triplet.path_cost (DTW-aligned, counter excluded).

    owners[k] is the sample of row k; the negative S is the ground truth of another sample, one draw per sample.
    """
    samples = sorted(set(owners), key=owners.index)
    assert len(samples) >= 2, "a negative needs another sample in the mini-batch"  # rounds never end on a 1-sample batch
    generator = torch.Generator().manual_seed(seed)
    negative = {}
    for s in samples:
        j = int(torch.randint(len(samples) - 1, (1,), generator=generator).item())
        negative[s] = samples[j + (j >= samples.index(s))]
    lengths = (trg[:, :, -1] != TARGET_PAD).sum(1).tolist()
    first_row = {s: owners.index(s) for s in samples}
    terms = []
    for k, s in enumerate(owners):
        anchor = trg[k, :lengths[k], :-1]
        d_positive = path_cost(anchor, skel_out[k, :lengths[k], :-1])
        n = first_row[negative[s]]
        with torch.no_grad():
            d_negative = path_cost(anchor, trg[n, :lengths[n], :-1])
        terms.append(torch.clamp(d_positive - d_negative + S["margin"], min=0.0))
    return torch.stack(terms)


def losses_for_texts(ids, texts, seed):
    """Pass 1 backward loss: T2P reads each candidate, teacher-forced on its sample's poses and scored against them."""
    S["model"].train()
    b = batch(ids, texts)
    S["pending"] = triplet_terms(teacher_forced(b), b.trg, list(ids), seed)
    values = S["pending"].tolist()
    common.check_finite(values, "T2P loss")
    return {"losses": values}


def own(ids, seed, pose_dir):
    """Pass 2: free-running poses for each sample's sentence (PT's own greedy counter decoding, eval mode, no gradient),
    converted for P2T as PT's DTW cuts them (dual-pose-conversion); then T2P's teacher-forced triplet term, kept for the step."""
    model = S["model"]
    model.eval()
    with torch.no_grad():
        output, _ = model.run_batch(batch=batch(ids), max_output_length=S["cfg"]["training"].get("max_output_length"))
    os.makedirs(pose_dir, exist_ok=True)
    files, frames = [], []
    for k, i in enumerate(ids):
        hyp = output[k, 1:]  # PT's calculate_dtw: drop the first (ground-truth) frame,
        cut = max(int(torch.argmax(hyp[:, -1])), 1)  # cut at the largest predicted counter value,
        poses = (hyp[:cut, :-1] * 3.0).cpu().numpy()  # drop the counter; undo pt_tools' division by 3
        assert np.isfinite(poses).all(), "non-finite T2P poses"
        files.append(os.path.join(pose_dir, "{}.npy".format(k)))
        np.save(files[-1], poses)
        frames.append(int(cut))
    model.train()
    b = batch(ids)
    S["pending"] = triplet_terms(teacher_forced(b), b.trg, list(ids), seed)
    values = S["pending"].tolist()
    common.check_finite(values, "T2P loss")
    return {"losses": values, "pose_files": files, "frames": frames}


def step(weights):
    out = common.weighted_step(S["model"], S["optimizer"], S["pending"], weights, S["clip"])
    S["pending"] = None
    return out


def evaluate():
    """PT's own dev validation with its training-loop arguments (DTW on its first 32 dev sentences): internal evidence."""
    tc = S["cfg"]["training"]
    batch_size = tc.get("eval_batch_size", tc["batch_size"])
    out = validate_on_data(model=S["model"], data=S["dev"], batch_size=batch_size,
                           max_output_length=tc.get("max_output_length"), eval_metric=tc.get("eval_metric", "dtw"),
                           loss_function=S["loss"], batch_type=tc.get("eval_batch_type", tc.get("batch_type", "sentence")),
                           type="val")
    S["model"].train()
    return {"dtw": float(out[0]), "regression_loss": float(out[1]), "sentences": len(out[5])}


def movement():
    return common.movement(S["model"], S["initial"], S["optimizer"])


def save(path):
    return common.save_state(path, S["model"], S["optimizer"])


def peak_memory():
    return {"peak_gpu_mib": round(torch.cuda.max_memory_allocated() / 2 ** 20)}


if __name__ == "__main__":
    common.serve({"init": init, "losses_for_texts": losses_for_texts, "own": own, "step": step, "evaluate": evaluate,
                  "movement": movement, "save": save, "peak_memory": peak_memory, "quit": lambda: {}})
