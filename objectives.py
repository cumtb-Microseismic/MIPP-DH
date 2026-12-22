import torch
from torch.nn import functional as F
from joint_model import at_p

def polarity_loss(dense, p, target, tier, physical, low_weight=0.5):
    sampled = at_p(dense, p).float()
    valid_p = (p >= 0) & (p < dense.shape[-1]) & physical
    mask = (target >= 0) & (tier > 0) & valid_p[..., None]
    weight = torch.where(tier == 1, 1.0, low_weight).to(sampled.dtype)
    losses, counts = [], []
    for c in range(3):
        one = mask[..., c]
        counts.append(int(one.sum()))
        if one.any():
            ce = F.cross_entropy(sampled[:, :, c][one], target[:, :, c][one], reduction="none")
            losses.append((ce * weight[:, :, c][one]).sum() / weight[:, :, c][one].sum())
    # Graph-connected zero is necessary for batches with no polarity annotation.
    result = torch.stack(losses).mean() if losses else dense.sum() * 0
    return result, sampled, counts

def balanced_coefficient(phase, polarity, probe, nominal, ratio=0.5):
    """Periodic feature-gradient norm cap, not a claim that tasks cannot conflict."""
    p_grad = torch.autograd.grad(phase, probe, retain_graph=True)[0]
    q_grad = torch.autograd.grad(polarity, probe, retain_graph=True)[0]
    p_norm, q_norm = float(p_grad.float().norm()), float(q_grad.float().norm())
    cap = ratio * max(p_norm, 1e-8) / max(q_norm, 1e-8)
    coefficient = min(nominal, max(cap, 1e-6))
    return coefficient, dict(phase_feature_gradient_norm=p_norm, polarity_feature_gradient_norm=q_norm,
                            nominal=nominal, effective=coefficient, requested_gradient_ratio=ratio)
