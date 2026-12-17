"""Run the members of a model on a batch and average them.

Per output group the softmax probabilities are averaged with equal weights over all members. With
``uncertainty`` the entropy of the mean (normalised by log2 of the class count) and the mutual information
(expected member entropy subtracted, as a share of the total entropy) are computed on the way, as
geoml-predict's ``--method ensemble`` with normalized_entropy and normalized_mi.
"""

import torch

from marinkart.inference.model import Model
from marinkart.inference.preprocess import make_steps


def entropy(p: torch.Tensor) -> torch.Tensor:
    """Entropy in bits over dim 1."""
    return -(p * torch.log2(p + 1e-8)).sum(dim=1, keepdim=True)


class Ensemble:
    """Callable: {input: (data, mask)} batch -> {output: tensor (batch, bands, h, w)}.

    Outputs per group ``g``: ``g`` (mean probabilities) and, with ``uncertainty``, ``g_normalized_entropy`` and
    ``g_normalized_mi`` (both in [0, 1]).
    """

    def __init__(self, model: Model, uncertainty: bool = True):
        self.model = model
        self.uncertainty = uncertainty
        pre = model.spec.get("preprocessing", {})
        self.steps = {k: make_steps(pre.get(k, [])) for k in model.inputs}

    @torch.no_grad()
    def __call__(self, batch: dict[str, tuple[torch.Tensor, torch.Tensor]]) -> dict[str, torch.Tensor]:
        x = torch.cat([self.steps[k](*batch[k]) for k in self.model.inputs], dim=1)
        sums: dict[str, torch.Tensor] = {}
        for member in self.model.members:
            logits = member(x)
            start = 0
            for name, size in self.model.groups:
                probs = torch.softmax(logits[:, start : start + size], dim=1)
                start += size
                self._add(sums, name, probs)
                if self.uncertainty:
                    self._add(sums, f"{name}_member_entropy", entropy(probs))
        n = len(self.model.members)
        result = {}
        for name, size in self.model.groups:
            mean = sums[name] / n
            result[name] = mean
            if self.uncertainty:
                total = entropy(mean)
                mi = total - sums[f"{name}_member_entropy"] / n
                result[f"{name}_normalized_entropy"] = total / torch.tensor(size, dtype=mean.dtype).log2()
                result[f"{name}_normalized_mi"] = mi / (total + 1e-8)
        return result

    @staticmethod
    def _add(sums: dict, name: str, x: torch.Tensor) -> None:
        sums[name] = x if name not in sums else sums[name].add_(x)
