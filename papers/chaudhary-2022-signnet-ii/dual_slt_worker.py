"""P2T worker of the dual-learning stage (our code): pinned neccam/slt (90588825, patches/01) under its own Python 3.7 / torch 1.4.

Started by dual_learning.py with cwd /slt and /envs/slt/bin/python; answers JSON-lines requests (dual_common.serve).
Nothing in slt is modified: the model, batches, optimizer, clipper and dev validation are slt's own; the per-sample loss is
slt's XentLoss (label smoothing 0, reduction sum) restricted to one sample; the two beam candidates come from slt's own
beam_search with only its final stacking block replaced (guess dual-nbest-extraction).
"""
import inspect
import sys

sys.path.insert(0, "/opt")

import numpy as np
import torch
import torch.nn.functional as F
from torchtext import data as tt

import dual_common as common
from signjoey import search
from signjoey.batch import Batch
from signjoey.builders import build_gradient_clipper, build_optimizer
from signjoey.data import load_data
from signjoey.helpers import load_config, set_seed
from signjoey.model import build_model
from signjoey.loss import XentLoss
from signjoey.prediction import validate_on_data

SEARCH_SHA256 = "48eeb17255647605f90e6020503e989e7d56f3cdb44a109aae2dff5ecf3dcec0"  # signjoey/search.py at 90588825 (patch 01 leaves it)
TAIL = '''    # from results to stacked outputs
    assert n_best == 1
    # only works for n_best=1 for now
    final_outputs = pad_and_stack_hyps(
        [r[0].cpu().numpy() for r in results["predictions"]], pad_value=pad_index
    )

    return final_outputs, None
'''
S = {}


def n_best_beam_search():
    """slt's beam_search, verbatim except the final block that stacks only the best hypothesis.

    When the top beam of a sample ends, slt adds every beam of that sample to its hypotheses and ranks them; this returns
    the ranked lists (results["predictions"], results["scores"]) instead of the first entry only.
    """
    assert common.sha256(search.__file__) == SEARCH_SHA256, "signjoey/search.py differs from the pinned file"
    source = inspect.getsource(search.beam_search)
    assert source.count(TAIL) == 1
    namespace = dict(vars(search))
    exec(compile(source.replace(TAIL, '    return results["predictions"], results["scores"]\n'), search.__file__, "exec"), namespace)
    return namespace["beam_search"]


def init(config, checkpoint, checkpoint_sha256, lr, seed, vocab_file, resume=None, dev_limit=None, deterministic=False):
    torch.backends.cudnn.deterministic, torch.backends.cudnn.benchmark = deterministic, False  # resume test only
    cfg = load_config(config)
    set_seed(seed)
    train, dev, _, gls_vocab, txt_vocab = load_data(data_cfg=cfg["data"])
    assert open(vocab_file).read().splitlines() == txt_vocab.itos, "text vocabulary differs from the P2T stage's txt.vocab"
    feature_size = cfg["data"]["feature_size"]
    model = build_model(cfg=cfg["model"], sgn_dim=feature_size, gls_vocab=gls_vocab, txt_vocab=txt_vocab,
                        do_recognition=False, do_translation=True)
    tc = cfg["training"]
    optimizer = build_optimizer(config=tc, parameters=model.parameters())
    if resume:
        common.load_state(resume, model, optimizer, lr, resume=True)
    else:
        assert common.sha256(checkpoint) == checkpoint_sha256, checkpoint
        common.load_state(checkpoint, model, optimizer, lr, resume=False)
    initial = torch.load(checkpoint, map_location="cpu")["model_state"]
    assert tc.get("label_smoothing", 0.0) == 0.0 and tc.get("translation_max_output_length") == 30
    S.update(cfg=cfg, model=model, optimizer=optimizer, clip=build_gradient_clipper(config=tc), txt_vocab=txt_vocab,
             fields=dict(train.fields), train={e.sequence: e for e in train.examples}, dev=dev, pad=model.txt_pad_index,
             sgn_dim=feature_size, initial={k: initial[k].clone() for k, _ in model.named_parameters()},
             beam=n_best_beam_search(), pending=None,
             xent=XentLoss(pad_index=model.txt_pad_index, smoothing=0.0).cuda())
    if dev_limit:  # resume test only: a fixed dev subset in file order
        S["dev"] = tt.Dataset(dev.examples[:dev_limit], dev.fields)
    return {"train_ids": sorted(S["train"]), "dev_sentences": len(S["dev"]), "params": sum(p.numel() for p in model.parameters()),
            "vocab": len(txt_vocab), "lr": [g["lr"] for g in optimizer.param_groups]}


def example(base, txt=None, sign=None):
    ex = tt.Example()
    for name in S["fields"]:
        setattr(ex, name, getattr(base, name))
    if txt is not None:
        ex.txt = S["fields"]["txt"].preprocess(txt)
    if sign is not None:  # same +1e-8 as slt's dataset loader
        ex.sgn = S["fields"]["sgn"].preprocess(torch.from_numpy(sign) + 1e-8)
    return ex


def batch(examples, is_train):
    d = S["cfg"]["data"]
    return Batch(torch_batch=tt.Batch(examples, S["dev"], device=None), txt_pad_index=S["pad"], sgn_dim=S["sgn_dim"],
                 is_train=is_train, use_cuda=True, frame_subsampling_ratio=d.get("frame_subsampling_ratio", None),
                 random_frame_subsampling=d.get("random_frame_subsampling", None),
                 random_frame_masking_ratio=d.get("random_frame_masking_ratio", None))


def per_sample_xent(b):
    """slt's translation loss (XentLoss, smoothing 0, reduction sum) for each sample separately; sums to slt's batch value."""
    decoder_outputs, _ = S["model"](sgn=b.sgn, sgn_mask=b.sgn_mask, sgn_lengths=b.sgn_lengths, txt_input=b.txt_input,
                                    txt_mask=b.txt_mask)
    log_probs = F.log_softmax(decoder_outputs[0], dim=-1)
    nll = F.nll_loss(log_probs.reshape(-1, log_probs.size(-1)), b.txt.reshape(-1), ignore_index=S["pad"], reduction="none")
    per_sample = nll.view(b.txt.shape).sum(1)
    assert torch.allclose(per_sample.sum(), S["xent"](log_probs, b.txt), rtol=1e-4), "per-sample sum differs from XentLoss"
    return per_sample


def candidates(ids, beam_size, check_against_slt=False):
    """Pass 1: P2T's beam_size best candidates per sample from its beam search on the sample's poses (dual-prediction-mode).

    check_against_slt (first step of a run): the first candidate must equal slt's own unmodified beam_search output."""
    model, tc = S["model"], S["cfg"]["training"]
    model.eval()
    with torch.no_grad():
        b = batch([S["train"][i] for i in ids], is_train=False)
        encoder_output, encoder_hidden = model.encode(sgn=b.sgn, sgn_mask=b.sgn_mask, sgn_length=b.sgn_lengths)
        predictions, scores = S["beam"](
            size=beam_size, encoder_hidden=encoder_hidden, encoder_output=encoder_output, src_mask=b.sgn_mask,
            embed=model.txt_embed, max_output_length=tc["translation_max_output_length"],
            alpha=tc.get("eval_translation_beam_alpha", -1), eos_index=model.txt_eos_index, pad_index=model.txt_pad_index,
            bos_index=model.txt_bos_index, decoder=model.decoder, n_best=beam_size)
        if check_against_slt:
            own, _ = search.beam_search(
                size=beam_size, encoder_hidden=encoder_hidden, encoder_output=encoder_output, src_mask=b.sgn_mask,
                embed=model.txt_embed, max_output_length=tc["translation_max_output_length"],
                alpha=tc.get("eval_translation_beam_alpha", -1), eos_index=model.txt_eos_index, pad_index=model.txt_pad_index,
                bos_index=model.txt_bos_index, decoder=model.decoder)
            slt_best = S["txt_vocab"].arrays_to_sentences(own, cut_at_eos=True)
    model.train()
    out, finished = [], []
    for preds in predictions:
        arrays = [p.cpu().numpy() for p in preds[:beam_size]]
        out.append([" ".join(words) for words in S["txt_vocab"].arrays_to_sentences(arrays, cut_at_eos=True)])
        finished.append([bool((a == model.txt_eos_index).any()) for a in arrays])
    reply = {"candidates": out, "finished": finished}
    if check_against_slt:
        reply["first_candidate_equals_slt_beam"] = [c[0] == " ".join(w) for c, w in zip(out, slt_best)]
    return reply


def losses_for_texts(ids, texts):
    """Pass 1 forward loss: cross-entropy of each candidate text given its sample's poses; kept for the weighted step."""
    S["model"].train()
    S["pending"] = per_sample_xent(batch([example(S["train"][i], txt=t) for i, t in zip(ids, texts)], is_train=True))
    values = S["pending"].tolist()
    common.check_finite(values, "P2T loss")
    return {"losses": values}


def losses_from_poses(ids, pose_files):
    """Pass 2 backward loss: cross-entropy of each sample's own sentence given T2P's free-running poses (dual-pose-conversion)."""
    S["model"].train()
    examples = [example(S["train"][i], sign=np.load(f).astype(np.float32)) for i, f in zip(ids, pose_files)]
    S["pending"] = per_sample_xent(batch(examples, is_train=True))
    values = S["pending"].tolist()
    common.check_finite(values, "P2T loss")
    return {"losses": values}


def step(weights):
    out = common.weighted_step(S["model"], S["optimizer"], S["pending"], weights, S["clip"])
    S["pending"] = None
    return out


def evaluate():
    """slt's own dev validation, with the arguments its training loop uses (greedy, max 30 words): BLEU-4 is internal evidence."""
    cfg, tc = S["cfg"], S["cfg"]["training"]
    res = validate_on_data(
        model=S["model"], data=S["dev"], batch_size=tc.get("eval_batch_size", tc["batch_size"]), use_cuda=True,
        batch_type=tc.get("eval_batch_type", tc.get("batch_type", "sentence")),
        dataset_version=cfg["data"].get("version", "phoenix_2014_trans"), sgn_dim=S["sgn_dim"], txt_pad_index=S["pad"],
        do_recognition=False, recognition_loss_function=None, recognition_loss_weight=None, recognition_beam_size=None,
        do_translation=True, translation_loss_function=S["xent"],
        translation_max_output_length=tc["translation_max_output_length"], level=cfg["data"]["level"],
        translation_loss_weight=tc.get("translation_loss_weight", 1.0),
        translation_beam_size=tc.get("eval_translation_beam_size", 1),
        translation_beam_alpha=tc.get("eval_translation_beam_alpha", -1),
        frame_subsampling_ratio=cfg["data"].get("frame_subsampling_ratio", None))
    S["model"].train()
    scores = res["valid_scores"]
    return {"bleu4": float(scores["bleu"]), "bleu_scores": {k: float(v) for k, v in scores["bleu_scores"].items()},
            "hypotheses": list(res["txt_hyp"])}


def movement():
    return common.movement(S["model"], S["initial"], S["optimizer"])


def save(path):
    return common.save_state(path, S["model"], S["optimizer"])


def peak_memory():
    return {"peak_gpu_mib": round(torch.cuda.max_memory_allocated() / 2 ** 20)}


if __name__ == "__main__":
    common.serve({"init": init, "candidates": candidates, "losses_for_texts": losses_for_texts,
                  "losses_from_poses": losses_from_poses, "step": step, "evaluate": evaluate, "movement": movement,
                  "save": save, "peak_memory": peak_memory, "quit": lambda: {}})
