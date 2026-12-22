"""The two places of the clipped term and the quantities of the gap identity (README, "The two forms").

ratio: [n_tokens]. terms: [n_tokens, n_channels], the signed channel terms c_k of the response of each token.
"""

import torch


def clipped(ratio, adv, eps):
    return torch.minimum(ratio * adv, torch.clamp(ratio, 1 - eps, 1 + eps) * adv)


def joint_term(ratio, terms, eps):
    return clipped(ratio, terms.sum(-1), eps)


def separate_term(ratio, terms, eps):
    return clipped(ratio.unsqueeze(-1), terms, eps).sum(-1)


def cancelled_mass(terms):
    return torch.minimum(terms.clamp(min=0).sum(-1), (-terms).clamp(min=0).sum(-1))


def clip_distance(ratio, eps):
    return torch.clamp(ratio, min=1 - eps) - torch.clamp(ratio, max=1 + eps)


TERM = {"joint": joint_term, "sep": separate_term}
