"""Multi-arrival replacement for the single-target phase objective.

The model still emits three logits (P/S/background) per sample and receiver.
No global time-softmax is used. The local radius only affects the training
loss. It places no restriction on finding peaks at inference time.
"""
from __future__ import annotations

import torch
from torch.nn import functional as F


LOCAL_RADIUS = 64  # samples, 32 ms at 2 kHz
NOISE_WEIGHT = 0.35


def _centres(picks, known):
    """Sort and deduplicate supervised picks; T denotes an unused slot."""
    n, t = known.shape
    if not picks.shape[-1]:
        picks = picks.new_full((n, 2, 1), -1)
    present = known.gather(1, picks.clamp(0, t - 1).flatten(1)).view_as(picks)
    centres = picks.masked_fill((picks < 0) | (picks >= t) | ~present, t)
    centres = centres.sort(-1).values
    if centres.shape[-1] > 1:
        duplicate = torch.cat((torch.zeros_like(centres[..., :1], dtype=torch.bool),
                               centres[..., 1:] == centres[..., :-1]), dim=-1)
        centres = centres.masked_fill(duplicate, t).sort(-1).values
    return centres


def _targets(centres, t):
    """Max over Gaussians of the same phase, then normalize across classes."""
    # Only the closest centre can maximize a Gaussian. Chunking bounds memory
    # when a batch contains many picks. There is no [N,2,K,T] gradient graph.
    grid = torch.arange(t, device=centres.device, dtype=torch.float32)
    nearest = grid.new_full((*centres.shape[:2], t), float("inf"))
    for block in centres.split(4, dim=-1):
        distance = (grid - block.float().unsqueeze(-1)).abs_()
        distance.masked_fill_(block.unsqueeze(-1) == t, float("inf"))
        nearest = torch.minimum(nearest, distance.amin(dim=-2))
    sigma = grid.new_tensor([8.0, 12.0]).view(1, 2, 1)
    y = torch.exp(-0.5 * (nearest / sigma).square())
    background = (1.0 - y.sum(1, keepdim=True)).clamp_min_(0.0)
    target = torch.cat((y, background), dim=1)
    return target / target.sum(1, keepdim=True).clamp_min_(1e-8)


def _peak_terms(logp, centres, known):
    """Each onset owns a local time distribution, clipped at same-phase midpoints."""
    t = logp.shape[-1]
    valid = centres < t
    offsets = torch.arange(-LOCAL_RADIUS, LOCAL_RADIUS + 1, device=logp.device)
    sample = centres.unsqueeze(-1) + offsets
    # A sample equidistant from two distinct peaks belongs to the earlier one.
    # The time normalizations for neighboring P (or neighboring S) peaks do
    # not share any samples. P and S still share a 3-class softmax.
    mid = (centres[..., 1:] + centres[..., :-1]) // 2
    mid = mid.masked_fill(centres[..., 1:] == t, t - 1)
    left = torch.cat((torch.full_like(centres[..., :1], -1), mid), dim=-1)
    right = torch.cat((mid, torch.full_like(centres[..., :1], t - 1)), dim=-1)
    local = (sample > left.unsqueeze(-1)) & (sample <= right.unsqueeze(-1))
    indices = sample.clamp(0, t - 1).flatten(2)
    local &= known[:, None].expand(-1, 2, -1).gather(2, indices).view_as(sample)
    local &= valid.unsqueeze(-1)
    z = logp[:, :2].gather(2, indices).view_as(sample)
    # Dummy slots need a finite normalizer but carry no loss or gradient.
    local[..., LOCAL_RADIUS] |= ~valid
    logq = F.log_softmax((z / 0.5).masked_fill(~local, float("-inf")), dim=-1)
    d = offsets.float().abs()
    cost = d + 0.5 * d.square() / (d + 8.0)
    temporal = (logq.exp() * cost).sum(-1) / 8.0
    point = -logq[..., LOCAL_RADIUS] / local.sum(-1).float().clamp_min(2).log()
    peak = -z[..., LOCAL_RADIUS]
    per_pick = 0.25 * temporal + 0.5 * point + 0.5 * peak
    return (per_pick * valid).sum() / valid.sum().clamp_min(1)


def phase_loss(logits, picks, physical, supervision):
    """Return one FP32 scalar for [B,R,3,T] logits.

    picks: [B,R,2,K] int64, P then S, with -1 for empty positions.
    physical: [B,R] bool. supervision: [B,R,T] bool (True = known).
    A supervised receiver with no valid picks is treated as background.
    A receiver with no supervised samples contributes nothing. A missing P
    or S is allowed. Mark genuinely unknown time spans False in supervision.

    Retains the original fully ramped coefficients and noise top-100 term.
    Each pick's temporal NLL is normalized by log(local supervised length),
    not by the padded tensor length. Mean over picks weights each onset once.
    """
    if logits.ndim != 4 or logits.shape[2] != 3 or not logits.shape[-1]:
        raise ValueError("Expected logits [B, R, 3, T] with T > 0")
    b, r, _, t = logits.shape
    if picks.ndim != 4 or picks.shape[:3] != (b, r, 2):
        raise ValueError("Expected picks [B, R, 2, K]")
    if physical.shape != (b, r) or supervision.shape != (b, r, t):
        raise ValueError("Expected physical [B, R] and supervision [B, R, T]")
    n = b * r
    known = (supervision.bool() & physical.bool().unsqueeze(-1)).reshape(n, t)
    centres = _centres(picks.long().reshape(n, 2, picks.shape[-1]), known)
    event = (centres < t).flatten(1).any(-1)
    noise = ~event & known.any(-1)
    flat = logits.float().reshape(n, 3, t).masked_fill(~known[:, None], 0.0)
    logp = F.log_softmax(flat, dim=1)
    target = _targets(centres, t)
    w = (0.25 + 4.0 * (target[:, 0] + target[:, 1])) * (known & event[:, None])
    sequence = (-(target * logp).sum(1) * w).sum() / w.sum().clamp_min(1e-8)
    events = sequence + _peak_terms(logp, centres, known)

    # Event-bearing traces can contain spurious peaks away from every labeled phase.
    # Penalize the highest background cross-entropies only on known samples where
    # both phase targets are below 0.0001; exclude padding, uncertain context and all arrivals.
    bg = known & event[:, None] & (target[:, 0] < 1e-4) & (target[:, 1] < 1e-4)
    k_bg = min(64,t)
    hard = (-logp[:, 2] * bg).topk(k_bg, dim=-1, sorted=False).values.sum(-1)
    hard = hard / bg.sum(-1).clamp(min=1,max=k_bg)
    events = events + 0.12 * hard.sum() / bg.any(-1).sum().clamp_min(1)

    allowed = known & noise[:, None]
    noise_ce = -(logp[:, 2] * allowed).sum() / allowed.sum().clamp_min(1)
    k = min(100, t)
    false_prob = -torch.expm1(logp[:, 2]) * allowed
    strongest = false_prob.topk(k, dim=-1, sorted=False).values.sum(-1)
    per_receiver = strongest / allowed.sum(-1).clamp(min=1, max=k)
    noise_loss = noise_ce + 0.6 * per_receiver.sum() / noise.sum().clamp_min(1)

    # Avoid host sync and return a graph-connected zero for an empty mask.
    norm = event.any().float() + NOISE_WEIGHT * noise.any().float()
    return (events + NOISE_WEIGHT * noise_loss) / norm.clamp_min(NOISE_WEIGHT)
