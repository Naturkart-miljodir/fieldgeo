"""Build a decoder ensemble from a model folder: ``model.json`` plus one ``.safetensors`` file per head.

The networks are a set of branches (frozen DINOv3 encoders and pass-through inputs) whose feature maps are
concatenated per scale and decoded by a small convolutional head. Only the heads are stored here. The DINOv3
features are read from precomputed embedding rasters (see scripts/embeddings/), so a branch is either the
embedding itself or an input passed through, optionally average-pooled to a coarser scale.
"""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file
from torch import nn


class DecoderHead(nn.Module):
    """Decoder head: one conv per level, BatchNorm, ReLU, bilinear 2x upsampling.

    Starts from the coarsest feature map and halves the scale per level; a feature map at a level's input scale
    is concatenated before that level, and one at the output scale before the final conv block.
    ``in_channels`` maps scale (metres per feature pixel) -> channel count of the fused features.
    """

    def __init__(self, in_channels: dict[int, int], decoder_channels: list[int], n_outputs: int):
        super().__init__()
        coarsest = max(in_channels)
        self.scales = [coarsest // 2 ** (i + 1) for i in range(len(decoder_channels))]
        self.decoder = nn.ModuleList()
        for i, out_ch in enumerate(decoder_channels):
            if i == 0:
                in_ch = in_channels[coarsest]
            else:
                in_ch = decoder_channels[i - 1] + in_channels.get(self.scales[i - 1], 0)
            self.decoder.append(
                nn.Sequential(
                    nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
                    nn.BatchNorm2d(out_ch),
                    nn.ReLU(inplace=True),
                    nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
                )
            )
        last = decoder_channels[-1]
        self.final_block = nn.Sequential(
            nn.Conv2d(last + in_channels.get(self.scales[-1], 0), last, kernel_size=3, padding=1),
            nn.BatchNorm2d(last),
            nn.ReLU(inplace=True),
        )
        self.final_conv = nn.Conv2d(last, n_outputs, kernel_size=1)

    def forward(self, features: dict[int, torch.Tensor]) -> torch.Tensor:
        x = self.decoder[0](features[max(features)])
        for i in range(1, len(self.decoder)):
            if self.scales[i - 1] in features:
                x = torch.cat([x, features[self.scales[i - 1]]], dim=1)
            x = self.decoder[i](x)
        if self.scales[-1] in features:
            x = torch.cat([x, features[self.scales[-1]]], dim=1)
        return self.final_conv(self.final_block(x))


@dataclass
class Branch:
    """One encoder branch: the (preprocessed) input ``key`` at ``scale`` metres per pixel, pooled by ``pool``."""

    key: str
    scale: int
    channels: int
    pool: int = 1

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        return F.avg_pool2d(x, kernel_size=self.pool, stride=self.pool) if self.pool > 1 else x


def fuse(branches: list[Branch], outputs: list[torch.Tensor]) -> dict[int, torch.Tensor]:
    """Concatenate the branch outputs per scale, in branch order."""
    by_scale: dict[int, list[torch.Tensor]] = {}
    for b, x in zip(branches, outputs, strict=True):
        by_scale.setdefault(b.scale, []).append(x)
    return {s: torch.cat(xs, dim=1) if len(xs) > 1 else xs[0] for s, xs in sorted(by_scale.items(), reverse=True)}


@dataclass
class Model:
    """A model folder loaded: its spec (model.json), branches and heads (in eval mode on ``device``)."""

    spec: dict
    branches: list[Branch]
    heads: list[DecoderHead]
    groups: list[tuple[str, int]]  # (output name, channels): a softmax per group

    @property
    def inputs(self) -> dict[str, dict]:
        return self.spec["inputs"]


def sha256(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load_model(folder: str | Path, device: str = "cpu") -> Model:
    """Read model.json, check the weight files against their sha256 and build the heads."""
    folder = Path(folder)
    spec = json.loads((folder / "model.json").read_text())
    branches = [Branch(**b) for b in spec["branches"]]
    in_channels: dict[int, int] = {}
    for b in branches:
        in_channels[b.scale] = in_channels.get(b.scale, 0) + b.channels
    groups = [(g["name"], len(g["levels"])) for g in spec["outputs"]]
    heads = []
    for member in spec["members"]:
        path = folder / member["weights"]
        if sha256(path) != member["sha256"]:
            raise ValueError(f"{path}: sha256 differs from model.json")
        head = DecoderHead(in_channels, spec["head"]["decoder_channels"], sum(n for _, n in groups))
        head.load_state_dict(load_file(path))
        heads.append(head.to(device).eval())
    return Model(spec, branches, heads, groups)
