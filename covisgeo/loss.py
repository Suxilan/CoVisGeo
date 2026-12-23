"""Bidirectional contrast and alignment to a detached two-hop prototype."""

import torch
from gmlab.losses.contracts import ContextualLoss
from gmlab.utils.distributed import gather_tensor, gather_tensor_with_grad
from torch.nn import functional as F


def ground_weights(values, known, valid):
    """Redistribute the mass of known positive pairs within each building."""
    eligible = known & valid
    scores = values.masked_fill(~eligible, 0)
    total = scores.sum(1, keepdim=True)
    scaled = scores * eligible.sum(1, keepdim=True) / total.clamp_min(1e-30)
    return torch.where(eligible & (total > 0), scaled, valid.float())


def pair_loss(anchors, targets, valid, weights):
    """Only other buildings supply negatives. Reverse rows use drone anchors."""
    count = len(anchors)
    scores = torch.einsum("ic,jkc->ijk", anchors, targets) / 0.1
    own = torch.eye(count, dtype=torch.bool, device=anchors.device)
    positive = scores[own]
    negatives = scores.masked_fill(own.unsqueeze(-1), -torch.inf)
    forward = F.softplus(negatives.flatten(1).logsumexp(1, keepdim=True) - positive)
    reverse = F.softplus(negatives.logsumexp(0) - positive)
    sizes = valid.sum(1)
    rows = (forward * weights).sum(1) / sizes.clamp_min(1)
    return rows.sum() / (sizes > 0).sum().clamp_min(1) + (
        reverse * weights
    ).sum() / sizes.sum().clamp_min(1)


def objective(query, visibility, known, weight):
    features = F.normalize(query.float(), dim=-1).reshape(-1, 6, query.shape[-1])
    ground, satellite, drones = features[:, 0], features[:, 1], features[:, 2:]
    zero = known & (visibility == 0)
    valid = ~(zero & zero.transpose(1, 2))
    gd = valid[:, 0, 2:]
    sd = valid[:, 1, 2:]
    weights = ground_weights(visibility[:, 0, 2:], known[:, 0, 2:], gd)
    direct = torch.ones_like(gd[:, :1])
    contrast = (
        pair_loss(ground, satellite[:, None], direct, direct)
        + pair_loss(ground, drones, gd, weights)
        + pair_loss(satellite, drones, sd, sd)
    ) / 6

    bridge = visibility[:, 0, 2:] * visibility[:, 2:, 1]
    bridge = bridge.masked_fill(~(known[:, 0, 2:] & known[:, 2:, 1]), 0)
    mass = bridge.sum(1, keepdim=True)
    normalized = bridge / mass.clamp_min(1e-12)
    prototype = F.normalize(
        torch.einsum("bi,bic->bc", normalized, drones.detach()), dim=1
    )
    cross = ground @ satellite.T / 0.1
    cross = cross.masked_fill(
        torch.eye(len(ground), device=query.device, dtype=torch.bool), -torch.inf
    )
    ground_loss = F.softplus(cross.logsumexp(1) - (ground * prototype).sum(1) / 0.1)
    satellite_loss = F.softplus(
        cross.logsumexp(0) - (satellite * prototype).sum(1) / 0.1
    )
    active = mass.squeeze(1) > 0
    alignment = ((ground_loss + satellite_loss) * active).sum() / (
        2 * active.sum().clamp_min(1)
    )
    return contrast + weight * alignment


class CoVisGeoLoss(ContextualLoss):
    def __init__(self, weight: float):
        super().__init__()
        self.weight = weight

    def forward(self, query, *, v, k, building):
        """Gather differentiable descriptors and matching metadata in rank order."""
        query = gather_tensor_with_grad(query).flatten(0, 1)
        v, k, building = [
            gather_tensor(item).flatten(0, 1) for item in (v, k, building)
        ]
        if len(building) != building.unique().numel():
            raise ValueError("A global batch may contain each building only once")
        with torch.autocast(query.device.type, enabled=False):
            return {"loss": objective(query, v, k, self.weight)}
