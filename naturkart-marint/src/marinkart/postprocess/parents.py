"""Parent polygon ids that neither the processing tiles nor the delivery grid split.

A tile numbers its polygons (``parent``) right before the delivery cut, so every
piece of the cut knows the polygon it came from. Only the tile seams are left. Per
tile, :func:`seam_records` lists for each parent the stretches of its boundary on
each straight edge of the tile core, and the pairs of parents with the same key
that share an edge inside the tile. At the merge, :func:`parent_ids` joins two
parents on the two sides of a core edge when their keys are equal and their
stretches overlap by at least max(0.1 m, half the shorter one), or both ends agree
within 2 cm; a corner contact never joins. Links are taken longest first, and one
that would join a same-key pair of one tile is skipped, so same-class neighbours
keep their own ids.
"""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely

PARENT_COL = "parent"
BURN_ID_COL = "burn_id"
MIN_OVERLAP_M = 0.1
END_TOL_M = 0.02


def _text(df: pd.DataFrame) -> pd.DataFrame:
    """Key values as text, every kind of null as "" (a tile without burn rows
    has NaN where the others have None)."""
    return df.astype(object).where(df.notna(), "").astype(str)


def _key(df: pd.DataFrame, key_cols: list[str]) -> np.ndarray:
    return _text(df[key_cols]).agg("|".join, axis=1).to_numpy()


def seam_records(gdf: gpd.GeoDataFrame, core_geom, key_cols: list[str], precision: float) -> pd.DataFrame:
    """Stretches per (parent, core edge) and same-key parent pairs of one tile.

    Rows with ``other == -1`` are stretches ``[lo, hi]`` in metres along ``edge``,
    measured from its lexicographically first end so that both tiles of a seam
    measure alike; the others are pairs ``(parent, other)`` that must stay apart.
    """
    cols = [PARENT_COL, "other", "edge", "lo", "hi"]
    if gdf.empty:
        return pd.DataFrame(columns=cols)
    tol = precision if precision > 0 else 1e-6
    parent = gdf[PARENT_COL].to_numpy(np.int64)
    rings, owner = shapely.get_rings(gdf.geometry.values, return_index=True)
    xy, ring = shapely.get_coordinates(rings, return_index=True)
    same = ring[1:] == ring[:-1]
    a, b, row = xy[:-1][same], xy[1:][same], owner[ring[:-1][same]]

    out = []
    ring = shapely.get_exterior_ring(shapely.get_parts(core_geom))
    core, part = shapely.get_coordinates(ring, return_index=True)
    edges = np.flatnonzero(part[1:] == part[:-1])
    for p0, p1 in zip(core[edges], core[edges + 1], strict=True):
        if tuple(p1) < tuple(p0):
            p0, p1 = p1, p0
        length = float(np.hypot(*(p1 - p0)))
        if length <= tol:
            continue
        u = (p1 - p0) / length
        da = np.abs(u[0] * (a[:, 1] - p0[1]) - u[1] * (a[:, 0] - p0[0]))
        db = np.abs(u[0] * (b[:, 1] - p0[1]) - u[1] * (b[:, 0] - p0[0]))
        ta, tb = (a - p0) @ u, (b - p0) @ u
        on = (da <= tol) & (db <= tol) & (np.minimum(ta, tb) >= -tol)
        on &= np.maximum(ta, tb) <= length + tol
        on &= np.abs(tb - ta) > tol
        if not on.any():
            continue
        s = pd.DataFrame(
            {
                PARENT_COL: parent[row[on]],
                "lo": np.minimum(ta, tb)[on],
                "hi": np.maximum(ta, tb)[on],
            }
        ).sort_values([PARENT_COL, "lo"])
        # merge the touching pieces of each parent into maximal stretches
        prev_hi = s.groupby(PARENT_COL).hi.cummax().shift()
        start = (s[PARENT_COL] != s[PARENT_COL].shift()) | (s.lo > prev_hi + tol)
        s["run"] = start.cumsum()
        s = s.groupby("run").agg({PARENT_COL: "first", "lo": "min", "hi": "max"})
        s["edge"] = "{:.2f},{:.2f},{:.2f},{:.2f}".format(*p0, *p1)
        s["other"] = -1
        out.append(s[cols])

    seam_parents = np.unique(np.concatenate([s[PARENT_COL] for s in out])) if out else []
    # same-key parents sharing an edge in this tile; resolve_overlaps nodes all
    # boundaries on one grid, so shared edges share their vertices
    rows = np.flatnonzero(np.isin(parent, seam_parents))
    if len(rows) > 1:
        sel = np.isin(row, rows)
        q = np.rint(np.hstack([a[sel], b[sel]]) / tol).astype(np.int64)
        swap = (q[:, 0] > q[:, 2]) | ((q[:, 0] == q[:, 2]) & (q[:, 1] > q[:, 3]))
        q[swap] = q[swap][:, [2, 3, 0, 1]]
        _, inv, cnt = np.unique(q, axis=0, return_inverse=True, return_counts=True)
        inv = inv.ravel()
        shared = np.flatnonzero(cnt[inv] == 2)
        order = shared[np.argsort(inv[shared], kind="stable")]
        i, j = row[sel][order[0::2]], row[sel][order[1::2]]
        key = _key(gdf, key_cols)
        keep = (parent[i] != parent[j]) & (key[i] == key[j])
        if keep.any():
            pairs = np.unique(np.sort(np.c_[parent[i][keep], parent[j][keep]], axis=1), axis=0)
            out.append(
                pd.DataFrame(
                    {
                        PARENT_COL: pairs[:, 0],
                        "other": pairs[:, 1],
                        "edge": None,
                        "lo": np.nan,
                        "hi": np.nan,
                    }
                )
            )
    if not out:
        return pd.DataFrame(columns=cols)
    return pd.concat(out, ignore_index=True)


def parent_ids(
    gdf: pd.DataFrame, tile_index: np.ndarray, seams: list[pd.DataFrame], key_cols
) -> tuple[np.ndarray, np.ndarray, dict]:
    """Parent id (1..K, in order of first row) and fragment number of every row.

    ``tile_index`` gives each row's position in ``seams``, the tiles'
    :func:`seam_records`; the rows of a tile are contiguous.
    """
    raw = (tile_index.astype(np.int64) << 32) | gdf[PARENT_COL].to_numpy(np.int64)
    node, nodes = pd.factorize(raw)
    _, first_row = np.unique(node, return_index=True)
    lookup = pd.Index(nodes)

    parts = [s.assign(tile=k) for k, s in enumerate(seams) if len(s)]
    allseams = pd.concat(parts, ignore_index=True) if parts else None
    links = pd.DataFrame(columns=["a", "b", "len"])
    cannot = np.empty((0, 2), np.int64)
    stats = {"seam_m": 0.0, "linked_m": 0.0}
    if allseams is not None:
        tile = allseams.tile.to_numpy(np.int64) << 32
        a = lookup.get_indexer(tile | allseams[PARENT_COL].to_numpy(np.int64))
        if (a < 0).any():
            raise RuntimeError("seam records name parents absent from their tile")
        allseams["node"] = a
        pair = allseams.other.to_numpy() >= 0
        if pair.any():
            b = lookup.get_indexer(tile[pair] | allseams.other.to_numpy(np.int64)[pair])
            cannot = np.c_[a[pair], b]
        st = allseams[~pair]
        stats["seam_m"] = float((st.hi - st.lo).sum()) / 2
        found = []
        for _, e in st.groupby("edge", sort=False):
            tiles = e.tile.unique()
            if len(tiles) != 2:
                continue
            s0 = e[e.tile == tiles[0]].sort_values("lo")
            s1 = e[e.tile == tiles[1]].sort_values("lo")
            # each side's stretches are disjoint, so both ends sort alike
            first = np.searchsorted(s1.hi.to_numpy(), s0.lo.to_numpy(), "right")
            last = np.searchsorted(s1.lo.to_numpy(), s0.hi.to_numpy(), "left")
            n = np.maximum(last - first, 0)
            if not n.any():
                continue
            i = np.repeat(np.arange(len(s0)), n)
            j = np.concatenate([np.arange(f, f + k) for f, k in zip(first, n, strict=True) if k])
            found.append(
                pd.DataFrame(
                    {
                        "a": s0.node.to_numpy()[i],
                        "b": s1.node.to_numpy()[j],
                        "lo0": s0.lo.to_numpy()[i],
                        "hi0": s0.hi.to_numpy()[i],
                        "lo1": s1.lo.to_numpy()[j],
                        "hi1": s1.hi.to_numpy()[j],
                    }
                )
            )
        if found:
            c = pd.concat(found, ignore_index=True)
            overlap = np.minimum(c.hi0, c.hi1) - np.maximum(c.lo0, c.lo1)
            shorter = np.minimum(c.hi0 - c.lo0, c.hi1 - c.lo1)
            ends = ((c.lo0 - c.lo1).abs() <= END_TOL_M) & ((c.hi0 - c.hi1).abs() <= END_TOL_M)
            ok = (overlap > 0) & ((overlap >= np.maximum(MIN_OVERLAP_M, 0.5 * shorter)) | ends)
            ra, rb = first_row[c.a.to_numpy()], first_row[c.b.to_numpy()]
            keys = gdf[key_cols]
            ka, kb = _key(keys.iloc[ra], key_cols), _key(keys.iloc[rb], key_cols)
            ok &= ka == kb
            c = c.assign(len=overlap)[ok]
            links = c.groupby(["a", "b"], as_index=False)["len"].sum()
            stats["linked_m"] = float(links.len.sum())

    # union-find over the links, longest first, refusing a cannot-link pair
    up: dict[int, int] = {}

    def find(x: int) -> int:
        root = x
        while up.get(root, root) != root:
            root = up[root]
        while up.get(x, x) != root:
            up[x], x = root, up[x]
        return root

    apart: dict[int, set[int]] = {}
    for x, y in cannot.tolist():
        apart.setdefault(x, set()).add(y)
        apart.setdefault(y, set()).add(x)
    skipped = 0
    links = links.sort_values("len", ascending=False, kind="stable")
    for x, y in zip(links.a.tolist(), links.b.tolist(), strict=True):
        rx, ry = find(x), find(y)
        if rx == ry:
            continue
        fx, fy = apart.get(rx, set()), apart.get(ry, set())
        small, other = (fx, ry) if len(fx) <= len(fy) else (fy, rx)
        if any(find(z) == other for z in small):
            skipped += 1
            continue
        up[ry] = rx
        if fy:
            apart[rx] = fx | apart.pop(ry)
    stats |= {"links": len(links), "links_skipped": skipped}

    root = np.arange(len(nodes))
    if up:
        keys = np.fromiter(up.keys(), np.int64, len(up))
        root[keys] = [find(int(k)) for k in keys]
    pid, _ = pd.factorize(root[node])
    part = pd.Series(pid).groupby(pid).cumcount().to_numpy() + 1
    return pid + 1, part, stats
