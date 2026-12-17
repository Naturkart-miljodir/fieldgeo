"""Ensemble over heads x input variants.

An input can have variants (a second ortho mosaic, other AlphaEarth years). Every head runs on every combination
of variants; an input marked ``variant_of`` another (an ortho's DINO embedding) takes the variant of that input.
Nodata in a variant is filled from the main raster of the input before preprocessing.

Per output group the softmax probabilities are averaged with equal weights over all members (heads x
combinations). For the class outputs the entropy of the mean (normalised by log2 of the class count) and the
mutual information (expected entropy subtracted, as a share of the total entropy) are
computed on the way, so the member probabilities are never stacked.
"""

import itertools

import torch

from naturkart.inference.model import Model, fuse
from naturkart.inference.preprocess import make_steps


def entropy(p: torch.Tensor) -> torch.Tensor:
    """Entropy in bits over dim 1."""
    return -(p * torch.log2(p + 1e-8)).sum(dim=1, keepdim=True)


class Ensemble:
    """Callable: {input: [(data, mask) per variant]} batch -> {output: tensor (batch, bands, h, w)}.

    Outputs per group ``g``: ``g`` (mean probabilities) and, with ``uncertainty``, ``g_normalized_entropy`` and
    ``g_normalized_mi`` (both in [0, 1]).
    """

    def __init__(self, model: Model, n_variants: dict[str, int], uncertainty: bool = True):
        self.model = model
        self.uncertainty = uncertainty
        self.steps = {k: make_steps(model.spec.get("preprocessing", {}).get(k, [])) for k in model.inputs}
        self.parent = {k: v.get("variant_of", k) for k, v in model.inputs.items()}
        for k, n in n_variants.items():
            if n != n_variants[self.parent[k]]:
                raise ValueError(f"{k} needs as many variants as {self.parent[k]}")
        # independent variant axes, in input order: every combination is a member
        self.axes = [k for k, n in n_variants.items() if n > 1 and self.parent[k] == k]
        self.n_variants = n_variants

    def __len__(self) -> int:
        n = len(self.model.heads)
        for k in self.axes:
            n *= self.n_variants[k]
        return n

    @torch.no_grad()
    def __call__(self, batch: dict[str, list[tuple[torch.Tensor, torch.Tensor]]]) -> dict[str, torch.Tensor]:
        pre: dict[str, list[torch.Tensor]] = {}
        for key, variants in batch.items():
            base = variants[0][0]
            pre[key] = [
                self.steps[key](base if v == 0 else torch.where(mask, x, base)) for v, (x, mask) in enumerate(variants)
            ]
        # branch outputs per variant of the branch's input; the variant of an input follows its parent axis
        branches = self.model.branches
        outs = [[b(x) for x in pre[b.key]] for b in branches]

        sums: dict[str, torch.Tensor] = {}
        n = 0
        for combo in itertools.product(*(range(self.n_variants[k]) for k in self.axes)):
            pick = dict(zip(self.axes, combo, strict=True))
            fused = fuse(branches, [outs[i][pick.get(self.parent[b.key], 0)] for i, b in enumerate(branches)])
            for head in self.model.heads:
                logits = head(fused)
                start = 0
                for name, size in self.model.groups:
                    probs = torch.softmax(logits[:, start : start + size], dim=1)
                    start += size
                    self._add(sums, name, probs)
                    if self.uncertainty:
                        self._add(sums, f"{name}_member_entropy", entropy(probs))
                n += 1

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
