"""Build a model from a model folder: ``model.json`` plus one ``.safetensors`` file per ensemble member.

Every member is a segmentation_models_pytorch Unet (the network the geoml configs train), built without
pretrained weights and loaded from its safetensors file after a sha256 check. The inputs, in the order of
``model.json``'s ``inputs``, are concatenated along the channel axis; the output channels are split into the
groups of ``outputs`` (one softmax per group).
"""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import segmentation_models_pytorch as smp
import torch
from safetensors.torch import load_file


@dataclass
class Model:
    """A model folder loaded: its spec (model.json) and members (in eval mode on ``device``)."""

    spec: dict
    members: list[torch.nn.Module]

    @property
    def inputs(self) -> dict[str, dict]:
        return self.spec["inputs"]

    @property
    def groups(self) -> list[tuple[str, int]]:
        """(output name, channels) in channel order."""
        return [(g["name"], len(g["levels"])) for g in self.spec["outputs"]]


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    return h.hexdigest()


def build_unet(network: dict) -> torch.nn.Module:
    """smp.Unet from the ``network`` block of model.json (encoder weights are not downloaded)."""
    return smp.Unet(
        encoder_name=network["encoder_name"],
        encoder_depth=network.get("encoder_depth", 5),
        encoder_weights=None,
        decoder_use_batchnorm=network.get("decoder_use_batchnorm", True),
        decoder_channels=network["decoder_channels"],
        in_channels=network["in_channels"],
        classes=network["classes"],
    )


def load_model(folder: str | Path, device: str = "cpu") -> Model:
    """Read model.json, check the weight files against their sha256 and build the members."""
    folder = Path(folder)
    spec = json.loads((folder / "model.json").read_text())
    n_in = sum(v["bands"] for v in spec["inputs"].values())
    n_out = sum(len(g["levels"]) for g in spec["outputs"])
    net = spec["network"]
    if (n_in, n_out) != (net["in_channels"], net["classes"]):
        raise ValueError(f"{folder}: inputs/outputs ({n_in}, {n_out}) do not match the network {net}")
    members = []
    for member in spec["members"]:
        path = folder / member["weights"]
        if sha256(path) != member["sha256"]:
            raise ValueError(f"{path}: sha256 differs from model.json (is git-lfs installed and pulled?)")
        unet = build_unet(net)
        unet.load_state_dict(load_file(path))
        members.append(unet.to(device).eval())
    return Model(spec, members)
