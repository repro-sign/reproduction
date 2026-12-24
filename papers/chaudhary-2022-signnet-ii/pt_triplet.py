"""SignNet II triplet term (Eq. 12-14), DTW-aligned: our implementation from the paper (preference level 3), not a patch.

Hooked into pinned Progressive Transformers from outside by install() (called by the launcher in t2p_pretrain.py);
the PT source stays as published plus the corrective patches/02-pt-resume-state.patch. Choices: guesses t2p-loss-weight,
triplet-margin, triplet-embedding-f, triplet-sequence-alignment, triplet-negative-selection, triplet-reduction,
triplet-normalization.

d(X, Y) = mean squared Euclidean distance between the 150 joint values (counter excluded) of the frame pairs on the
optimal DTW path (standard DTW: steps (1,1), (1,0), (0,1), minimising the summed cost; then divided by the path length).
The path is found without gradients; the cost along it is computed in torch, so gradients flow into the prediction.
Per sample i: max(0, d(B_i, T_i) - d(B_i, S_j) + margin), j uniform over the other samples of the batch; summed.
"""
import numpy as np
import torch

from constants import TARGET_PAD


def dtw_path(cost):
    """Optimal DTW path through an n x m cost matrix, as index arrays (rows, cols)."""
    n, m = cost.shape
    acc = np.full((n + 1, m + 1), np.inf)
    acc[0, 0] = 0.0
    for k in range(2, n + m + 1):  # anti-diagonals i + j = k (1-based); each depends only on the two before it
        i = np.arange(max(1, k - m), min(n, k - 1) + 1)
        j = k - i
        acc[i, j] = cost[i - 1, j - 1] + np.minimum(np.minimum(acc[i - 1, j - 1], acc[i - 1, j]), acc[i, j - 1])
    rows, cols, i, j = [n - 1], [m - 1], n, m
    while (i, j) != (1, 1):
        i, j = min(((i - 1, j - 1), (i - 1, j), (i, j - 1)), key=lambda s: acc[s])
        rows.append(i - 1)
        cols.append(j - 1)
    return np.array(rows[::-1]), np.array(cols[::-1])


def path_cost(x, y):
    with torch.no_grad():
        cost = ((x[:, None, :] - y[None, :, :]) ** 2).sum(-1).double().cpu().numpy()
    rows, cols = dtw_path(cost)
    rows, cols = torch.as_tensor(rows, device=x.device), torch.as_tensor(cols, device=x.device)
    return ((x[rows] - y[cols]) ** 2).sum(-1).mean()


def triplet_dtw_loss(skel_out, trg, margin):
    """Summed hinge over the batch; skel_out and trg are (batch, frames, 150 joints + counter), padding = TARGET_PAD."""
    lengths = (trg[:, :, -1] != TARGET_PAD).sum(1).tolist()
    total = skel_out.new_zeros(())
    if len(lengths) < 2:  # no other sample to draw a negative from
        return total
    for i, length in enumerate(lengths):
        j = int(torch.randint(len(lengths) - 1, (1,)).item())
        j += j >= i
        anchor = trg[i, :length, :-1]
        d_positive = path_cost(anchor, skel_out[i, :length, :-1])
        with torch.no_grad():
            d_negative = path_cost(anchor, trg[j, :lengths[j], :-1])
        total = total + torch.clamp(d_positive - d_negative + margin, min=0.0)
    return total


def install(margin):
    """Add the term to PT's batch loss in training mode, before PT divides it by the batch size (triplet-normalization).

    PT's Model.get_loss_for_batch calls self.forward and returns only the loss, so forward is wrapped to keep the
    prediction of the current training batch. Validation (eval mode) keeps PT's MSE loss and DTW metric unchanged.
    """
    import model as pt_model  # PT's model.py; the launcher runs with cwd /pt
    forward, get_loss = pt_model.Model.forward, pt_model.Model.get_loss_for_batch

    def keep_output(self, *args, **kwargs):
        out = forward(self, *args, **kwargs)
        self.last_skel_out = out[0] if self.training else None
        return out

    def with_triplet(self, batch, loss_function):
        batch_loss, noise = get_loss(self, batch, loss_function)
        if self.training:
            batch_loss = batch_loss + triplet_dtw_loss(self.last_skel_out, batch.trg, margin)
        return batch_loss, noise

    pt_model.Model.forward, pt_model.Model.get_loss_for_batch = keep_output, with_triplet


def selftest():
    """Run in the container before the preflight trains: DTW against a naive version, gradients, edge cases."""
    rng = np.random.RandomState(0)
    for n, m in [(1, 1), (1, 7), (7, 1), (5, 9), (40, 33), (120, 115)]:
        cost = rng.rand(n, m)
        naive = np.full((n + 1, m + 1), np.inf)
        naive[0, 0] = 0.0
        for a in range(1, n + 1):
            for b in range(1, m + 1):
                naive[a, b] = cost[a - 1, b - 1] + min(naive[a - 1, b - 1], naive[a - 1, b], naive[a, b - 1])
        rows, cols = dtw_path(cost)
        steps = set(zip(np.diff(rows).tolist(), np.diff(cols).tolist()))
        assert (rows[0], cols[0], rows[-1], cols[-1]) == (0, 0, n - 1, m - 1) and steps <= {(1, 1), (1, 0), (0, 1)}
        assert abs(cost[rows, cols].sum() - naive[n, m]) < 1e-9, (n, m)
    x = torch.randn(6, 150, dtype=torch.double)
    y = torch.randn(8, 150, dtype=torch.double, requires_grad=True)
    assert torch.autograd.gradcheck(lambda t: path_cost(x, t), (y,))
    out = torch.randn(3, 10, 151, requires_grad=True)
    trg = torch.randn(3, 10, 151)
    trg[1, 6:] = TARGET_PAD
    assert float(triplet_dtw_loss(out[:1], trg[:1], 0.2)) == 0.0
    loss = triplet_dtw_loss(out, trg, 0.2)
    loss.backward()
    assert loss.item() >= 0.0 and float(out.grad[1, 6:].abs().sum()) == 0.0 and float(out.grad[:, :, -1].abs().sum()) == 0.0
    print("triplet selftest ok", flush=True)
