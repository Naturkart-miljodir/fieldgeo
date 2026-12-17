"""Export the greenlidar network weights of a pcml Lightning checkpoint to safetensors (no pcml needed).

Keeps the ``network.network.`` entries (SparseBEVNet inside pcml's network wrapper), strips the prefix, checks the
normalisation divisors stored in the checkpoint against model.json, runs the forward pass of
marinkart.greenlidar.network on a synthetic window and requires it to read every exported tensor, then writes the
file and its provenance (sha256, source checkpoint name and sha256, epoch, step) into the member of model.json.

Example:
    uv run python scripts/export_greenlidar_checkpoint.py "ckpt/epoch=94-step=47500.ckpt" \\
        models/greenlidar/marine_v5_final marine_v5_final_e94.safetensors
"""

import json
from pathlib import Path

import click
import torch
from loguru import logger
from safetensors.torch import save_file

from marinkart.greenlidar.network import forward
from marinkart.inference.model import sha256

PREFIX = "network.network."
NORM_KEY = "network.pre_processing.1.values"


class Recording(dict):
    """A dict that remembers which keys were read."""

    def __init__(self, *args):
        super().__init__(*args)
        self.read = set()

    def __getitem__(self, key):
        self.read.add(key)
        return super().__getitem__(key)

    def get(self, key, default=None):
        if key in self:
            self.read.add(key)
        return super().get(key, default)


def synthetic_window(n: int = 4000, seed: int = 0) -> torch.Tensor:
    """A 32 m window: a sloping seabed with some canopy and a water surface, features in their training ranges."""
    g = torch.Generator().manual_seed(seed)
    xy = torch.rand(n, 2, generator=g) * 32 - 16
    z = torch.where(torch.rand(n, generator=g) < 0.3, torch.zeros(n), -4 + 0.1 * xy[:, 0])
    z = z + torch.rand(n, generator=g) * 0.5
    rgb = torch.rand(n, 3, generator=g) * 65535
    returns = torch.randint(1, 4, (n, 2), generator=g).float()
    return torch.cat([xy, z[:, None], torch.rand(n, 1, generator=g), rgb, returns], dim=1)


@click.command()
@click.argument("ckpt", type=click.Path(exists=True, path_type=Path))
@click.argument("model_dir", type=click.Path(exists=True, file_okay=False, path_type=Path))
@click.argument("name")
def main(ckpt: Path, model_dir: Path, name: str) -> None:
    checkpoint = torch.load(ckpt, map_location="cpu", weights_only=False)
    state = checkpoint["state_dict"]
    weights = {k[len(PREFIX):]: v.contiguous() for k, v in state.items() if k.startswith(PREFIX)}
    if not weights:
        raise click.ClickException(f"{ckpt}: no {PREFIX}* entries")
    spec = json.loads((model_dir / "model.json").read_text())
    stored = state[NORM_KEY].tolist()
    if stored != spec["normalization"]["values"]:
        raise click.ClickException(f"normalisation in the checkpoint {stored} != model.json")
    recording = Recording(weights)
    points = synthetic_window()
    out = forward(points, torch.tensor([10.5, 6.9e6 + 0.25, 0.0], dtype=torch.float64), recording, spec)
    unused = {k for k in weights if not k.endswith("num_batches_tracked")} - recording.read
    if unused:
        raise click.ClickException(f"the forward pass does not read {sorted(unused)}")
    for head, k in spec["network"]["heads"].items():
        if out[head].shape != (points.shape[0], k) or not torch.isfinite(out[head]).all():
            raise click.ClickException(f"head {head}: output {tuple(out[head].shape)} not finite or not {k} classes")
    member = next((m for m in spec["members"] if m["weights"] == name), None)
    if member is None:
        raise click.ClickException(f"{model_dir}/model.json has no member with weights {name}")
    path = model_dir / name
    save_file(weights, path, metadata={"source": ckpt.name})
    member |= {"sha256": sha256(path), "source_checkpoint": ckpt.name, "source_sha256": sha256(ckpt),
               "epoch": int(checkpoint["epoch"]), "global_step": int(checkpoint["global_step"])}
    (model_dir / "model.json").write_text(json.dumps(spec, indent=1, ensure_ascii=False) + "\n")
    logger.info(f"{path}: {len(weights)} tensors, sha256 {member['sha256']} written to model.json")


if __name__ == "__main__":
    main()
