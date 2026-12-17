"""The greenlidar network's forward pass, inference only, in plain torch.

One window of points in, class logits per point out. The points carry the features of ``model.json``
(x, y, z, intensity_n, red, green, blue, return_number, number_of_returns) with x, y, z centred on the window's
mean point (the centre itself, float64, is passed separately). The pass:

1. **Voxels.** 0.2 m voxels; each voxel's features are the mean over its points of (offset from the voxel centre in
   voxel units, the centred xyz, the other features), then scaled by the ``normalization`` divisors.
2. **Sparse residual U-Net.** Five levels (stride 2 between them), two pre-activation residual blocks of 3x3x3
   submanifold convolutions per level on each side, skip connections by concatenation.
3. **1 m columns.** Each point takes its voxel's features; the points are pooled per 1 m cell on the world lattice
   (max, mean, log point count) into a 2D grid.
4. **2D CNN.** Three 3x3 convolutions (BatchNorm, ReLU); cells without points are set back to zero after each layer,
   so a window's result does not depend on the grid around it.
5. **Heads.** One 1x1 convolution per head (substrate, vegetation), logits per cell, handed to every point of it.

Weights are a flat dict of tensors (the safetensors file), named as in the training code.
"""

import torch
import torch.nn.functional as F

BN_EPS = 1e-5


def batch_norm(x: torch.Tensor, w: dict, name: str) -> torch.Tensor:
    """BatchNorm in evaluation mode (running statistics), for [N, C] and [N, C, H, W]."""
    return F.batch_norm(x, w[f"{name}.running_mean"], w[f"{name}.running_var"], w[f"{name}.weight"],
                        w[f"{name}.bias"], training=False, eps=BN_EPS)


def encode(coords: torch.Tensor, shape: torch.Tensor) -> torch.Tensor:
    """Integer voxel coordinates [V, 3] to one int64 key each."""
    sy, sz = int(shape[1]), int(shape[2])
    return (coords[:, 0] * sy + coords[:, 1]) * sz + coords[:, 2]


def decode(keys: torch.Tensor, shape: torch.Tensor) -> torch.Tensor:
    sy, sz = int(shape[1]), int(shape[2])
    z = keys % sz
    rest = torch.div(keys, sz, rounding_mode="floor")
    return torch.stack([torch.div(rest, sy, rounding_mode="floor"), rest % sy, z], dim=-1)


def voxelize(points: torch.Tensor, voxel_size: float, align: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor,
                                                                            torch.Tensor]:
    """(voxel coords [V, 3], grid shape [3], point -> voxel [M], voxel features [V, 6 + F - 3]).

    The grid is shifted into the non-negative octant by a multiple of ``align`` voxels (the U-Net's total stride), so
    the coarser levels fall the same way whatever the window's extent.
    """
    xyz = points[:, :3]
    scaled = xyz / voxel_size
    grid = torch.floor(scaled).long()
    shift = torch.div(grid.min(dim=0).values, align, rounding_mode="floor") * align
    grid = grid - shift
    shape = grid.max(dim=0).values + 1
    keys, point_to_voxel = torch.unique(encode(grid, shape), return_inverse=True)
    coords = decode(keys, shape)
    feats = torch.cat([scaled - torch.floor(scaled) - 0.5, xyz, points[:, 3:]], dim=-1)
    total = feats.new_zeros(keys.shape[0], feats.shape[1]).index_add_(0, point_to_voxel, feats)
    count = torch.bincount(point_to_voxel, minlength=keys.shape[0]).clamp(min=1)
    return coords, shape, point_to_voxel, total / count.unsqueeze(-1).to(total.dtype)


KERNEL = torch.stack(torch.meshgrid(*[torch.arange(-1, 2)] * 3, indexing="ij"), dim=-1).reshape(-1, 3)  # 27 x 3


def neighbours(coords: torch.Tensor, shape: torch.Tensor) -> torch.Tensor:
    """[27, V] row of each voxel's neighbour at every kernel offset, V where there is none."""
    n = coords.shape[0]
    keys = encode(coords, shape)
    order = torch.argsort(keys)
    sorted_keys = keys[order]
    index = torch.empty((KERNEL.shape[0], n), dtype=torch.long, device=coords.device)
    for k, offset in enumerate(KERNEL.to(coords.device)):
        nb = coords + offset
        inside = ((nb >= 0) & (nb < shape)).all(dim=-1)
        nkeys = encode(nb, shape)
        pos = torch.searchsorted(sorted_keys, nkeys).clamp(max=n - 1)
        index[k] = torch.where(inside & (sorted_keys[pos] == nkeys), order[pos], n)
    return index


def submanifold_conv(feats: torch.Tensor, index: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """3x3x3 submanifold convolution: output voxels are the input voxels. ``weight`` is [27, C_in, C_out]."""
    padded = torch.cat([feats, feats.new_zeros(1, feats.shape[1])])
    out = feats.new_zeros(feats.shape[0], weight.shape[2])
    for k in range(weight.shape[0]):
        out += padded[index[k]] @ weight[k]
    return out


def coarsen(coords: torch.Tensor, shape: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor,
                                                                 torch.Tensor]:
    """(parent coords, parent shape, parent row per voxel, child offset 0-7 per voxel) under a stride-2 step."""
    parent = torch.div(coords, 2, rounding_mode="floor")
    delta = coords - 2 * parent
    offset = delta[:, 0] * 4 + delta[:, 1] * 2 + delta[:, 2]
    parent_shape = torch.div(shape + 1, 2, rounding_mode="floor")
    keys, parent_index = torch.unique(encode(parent, parent_shape), return_inverse=True)
    return decode(keys, parent_shape), parent_shape, parent_index, offset


def conv_down(feats: torch.Tensor, parent: torch.Tensor, offset: torch.Tensor, n_parents: int,
              weight: torch.Tensor) -> torch.Tensor:
    """Kernel-2 stride-2 convolution: each parent sums its children, each through its offset's matrix."""
    out = feats.new_zeros(n_parents, weight.shape[2])
    for k in range(8):
        rows = (offset == k).nonzero(as_tuple=True)[0]
        if rows.numel():
            out.index_add_(0, parent[rows], (feats[rows] @ weight[k]).to(out.dtype))  # autocast: product in bf16
    return out


def conv_up(feats: torch.Tensor, parent: torch.Tensor, offset: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Inverse of :func:`conv_down`: each child reads its parent through its offset's matrix."""
    out = feats.new_zeros(offset.shape[0], weight.shape[2])
    for k in range(8):
        rows = (offset == k).nonzero(as_tuple=True)[0]
        if rows.numel():
            out[rows] = (feats[parent[rows]] @ weight[k]).to(out.dtype)
    return out


def residual_block(x: torch.Tensor, index: torch.Tensor, w: dict, name: str) -> torch.Tensor:
    out = submanifold_conv(F.relu(batch_norm(x, w, f"{name}.norm1")), index, w[f"{name}.conv1.weight"])
    out = submanifold_conv(F.relu(batch_norm(out, w, f"{name}.norm2")), index, w[f"{name}.conv2.weight"])
    shortcut = w.get(f"{name}.shortcut.weight")
    return out + (x if shortcut is None else F.linear(x, shortcut))


def backbone(coords: torch.Tensor, shape: torch.Tensor, feats: torch.Tensor, w: dict, levels: int,
             block_reps: int) -> torch.Tensor:
    """Sparse residual U-Net: [V, C_in] voxel features to [V, planes[0]]."""
    index, parent, offset, sizes = [], [], [], []
    for _ in range(levels):
        index.append(neighbours(coords, shape))
        sizes.append(coords.shape[0])
        coords, shape, p, o = coarsen(coords, shape)
        parent.append(p)
        offset.append(o)
    x = submanifold_conv(feats, index[0], w["backbone.stem.weight"])
    skips = []
    for i in range(levels):
        for j in range(block_reps):
            x = residual_block(x, index[i], w, f"backbone.enc_blocks.{i}.{j}")
        if i < levels - 1:
            skips.append(x)
            x = F.relu(batch_norm(x, w, f"backbone.down_norm.{i}"))
            x = conv_down(x, parent[i], offset[i], sizes[i + 1], w[f"backbone.down.{i}.weight"])
    for i in reversed(range(levels - 1)):
        x = F.relu(batch_norm(x, w, f"backbone.up_norm.{i}"))
        x = torch.cat([skips[i], conv_up(x, parent[i], offset[i], w[f"backbone.up.{i}.weight"])], dim=-1)
        for j in range(block_reps):
            x = residual_block(x, index[i], w, f"backbone.dec_blocks.{i}.{j}")
    return F.relu(batch_norm(x, w, "backbone.out_norm"))


def columns(point_feats: torch.Tensor, xy: torch.Tensor, center: torch.Tensor, cell: float, w: dict,
            bev_layers: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-cell 2D features [cells, C] after the 2D CNN, and the cell row of each point.

    Cells are ``cell``-metre squares on the world lattice: the window centre's sub-cell part is added back to the
    centred coordinates before flooring.
    """
    c = center[:2].double()
    frac = (c - torch.floor(c / cell) * cell).float()
    ij = torch.floor((xy + frac) / cell).long()
    rel = ij - ij.min(dim=0).values
    h, wd = int(rel[:, 0].max()) + 1, int(rel[:, 1].max()) + 1
    cells, inverse = torch.unique(rel[:, 0] * wd + rel[:, 1], return_inverse=True)
    n, ch = cells.shape[0], point_feats.shape[1]
    fmax = point_feats.new_full((n, ch), float("-inf")).scatter_reduce(
        0, inverse[:, None].expand(-1, ch), point_feats, "amax")
    count = point_feats.new_zeros(n).index_add_(0, inverse, torch.ones_like(inverse, dtype=point_feats.dtype))
    fmean = point_feats.new_zeros((n, ch)).index_add_(0, inverse, point_feats) / count[:, None]
    grid = point_feats.new_zeros((h * wd, 2 * ch + 1))
    grid[cells] = torch.cat([fmax, fmean, torch.log1p(count)[:, None]], dim=1)
    x = grid.view(1, h, wd, -1).permute(0, 3, 1, 2)
    occupied = torch.zeros(h * wd, dtype=x.dtype, device=x.device)
    occupied[cells] = 1
    occupied = occupied.view(1, 1, h, wd)
    for layer in range(bev_layers):
        x = F.conv2d(x, w[f"bev.{3 * layer}.weight"], padding=1)
        x = F.relu(batch_norm(x, w, f"bev.{3 * layer + 1}")) * occupied
    return x.permute(0, 2, 3, 1).reshape(h * wd, -1)[cells], inverse


@torch.no_grad()
def forward(points: torch.Tensor, center: torch.Tensor, w: dict, spec: dict) -> dict[str, torch.Tensor]:
    """Logits per point and head, ``{head: [M, classes]}``, for one window.

    ``points`` [M, F] float32 in the order of ``spec["features"]``, xyz centred on ``center`` [3] (float64);
    ``spec`` is model.json.
    """
    net, norm = spec["network"], spec["normalization"]
    coords, shape, point_to_voxel, feats = voxelize(points, net["voxel_size"], net["align"])
    channels = torch.as_tensor(norm["channels"], device=feats.device)
    feats[:, channels] = feats[:, channels] / torch.as_tensor(norm["values"], dtype=feats.dtype,
                                                               device=feats.device)
    voxel = backbone(coords, shape, feats, w, len(net["planes"]), net["block_reps"])
    cell_feats, inverse = columns(voxel[point_to_voxel], points[:, :2], center, net["cell_size"], w,
                                  net["bev_layers"])
    out = {}
    for head in net["heads"]:
        logits = F.conv2d(cell_feats[:, :, None, None], w[f"heads.{head}.weight"], w[f"heads.{head}.bias"])
        out[head] = logits.flatten(1)[inverse]
    return out
