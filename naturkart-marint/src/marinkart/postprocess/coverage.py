"""Coverage-preserving simplification and Taubin smoothing of class polygons.

The chain for one coverage is: densify -> coverage_simplify -> split into shared
arcs -> Taubin on interior arcs (junctions and outer arcs pinned) -> re-node and
polygonize -> recover each face's class. The pipeline then runs a final, light
coverage_simplify to drop the vertices that the smoothing leaves nearly in line.

Simplifying first removes the pixel staircase of the raster edges, which direct
smoothing would leave as small wiggles. Taubin smooths without adding vertices
(Chaikin corner cutting doubles them every iteration), and its lambda/mu pair keeps
the shrinkage of plain Laplacian smoothing small. It moves borders somewhat more
than corner cutting.

Because outer arcs are pinned, the boundary of the input coverage comes out
unsmoothed. On a buffered tile that boundary is the buffer edge, which the caller
discards, so the core is unaffected.
"""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from loguru import logger

from marinkart.postprocess.burn import polygon_parts


def densify(gdf: gpd.GeoDataFrame, segment_length: float) -> gpd.GeoDataFrame:
    """Insert a vertex every ``segment_length`` along each ring.

    Raster vectorisation merges collinear runs, so a straight edge carries
    vertices only at its own corners while the neighbour has vertices where other
    regions meet it. GEOS needs shared edges to match vertex for vertex, and its
    CoverageSimplifier behaves unpredictably otherwise. Densifying at the pixel
    size puts a vertex on every pixel corner; simplification removes them again.
    """
    out = gdf.copy()
    out["geometry"] = shapely.segmentize(out.geometry.values, max_segment_length=segment_length)
    return out


def coverage_vw(gdf: gpd.GeoDataFrame, tolerance: float) -> gpd.GeoDataFrame:
    """Topology-preserving Visvalingam-Whyatt on shared edges (GEOS CoverageSimplifier)."""
    out = gdf.copy()
    out["geometry"] = shapely.coverage_simplify(out.geometry.values, tolerance=tolerance, simplify_boundary=False)
    return out


TAUBIN_LAMBDA = 0.5
TAUBIN_MU = -0.53


def _laplacian_step(coords: np.ndarray, factor: float, closed: bool) -> np.ndarray:
    """Move every vertex ``factor`` of the way towards the midpoint of its neighbours.

    Endpoints of an open arc are held fixed, because they are junctions shared
    with other arcs.
    """
    if closed:
        points = coords[:-1]
        mid = (np.roll(points, 1, axis=0) + np.roll(points, -1, axis=0)) / 2
        moved = points + factor * (mid - points)
        return np.vstack([moved, moved[:1]])
    out = coords.copy()
    if len(coords) > 2:
        mid = (coords[:-2] + coords[2:]) / 2
        out[1:-1] = coords[1:-1] + factor * (mid - coords[1:-1])
    return out


def taubin_coords(coords: np.ndarray, closed: bool, iterations: int) -> np.ndarray:
    """Taubin lambda/mu smoothing: a shrinking step, then an inflating one, per iteration.

    A low-pass filter on the vertex sequence: corners are rounded, straight runs
    stay straight, and the vertex count does not change.
    """
    for _ in range(iterations):
        coords = _laplacian_step(coords, TAUBIN_LAMBDA, closed)
        coords = _laplacian_step(coords, TAUBIN_MU, closed)
    return coords


def to_arcs(gdf: gpd.GeoDataFrame) -> np.ndarray:
    """Split a coverage into maximal arcs between junctions."""
    noded = shapely.union_all(shapely.boundary(gdf.geometry.values))
    return shapely.get_parts(shapely.line_merge(noded))


def outer_arc_mask(arcs: np.ndarray, gdf: gpd.GeoDataFrame, eps: float = 1e-6) -> np.ndarray:
    """True for arcs used by exactly one polygon (coverage edge or nodata edge).

    Tests a point in the middle of each arc's first segment, which is away from
    any junction, against the polygons with a tiny distance tolerance.
    """
    coords = [shapely.get_coordinates(a) for a in arcs]
    mids = shapely.points(np.array([(c[0] + c[1]) / 2 for c in coords]))
    tree = shapely.STRtree(gdf.geometry.values)
    arc_idx, _ = tree.query(mids, predicate="dwithin", distance=eps)
    counts = np.bincount(arc_idx, minlength=len(arcs))
    return counts <= 1


def rebuild(arcs: list, template: gpd.GeoDataFrame, min_overlap: float = 0.5) -> tuple[gpd.GeoDataFrame, dict]:
    """Node the arcs, polygonize, and recover each face's class from the template.

    polygonize does not node its input and silently drops faces it cannot close;
    smoothing moves vertices, so arcs may cross. Unioning first inserts a node at
    every crossing.

    Class recovery: the template polygon holding the face's representative point,
    if it covers at least ``min_overlap`` of the face. Otherwise (the point misses,
    or the smoothing moved a border past it into a neighbour) the class of the
    template polygon with the largest overlap is used; faces whose point misses and
    that overlap the template by less than ``min_overlap`` of their area are
    enclosed nodata and are dropped rather than given a class, which would invent
    area.
    """
    noded = shapely.get_parts(shapely.union_all(np.asarray(arcs, dtype=object)))
    faces = shapely.get_parts(shapely.polygonize(noded))
    out = gpd.GeoDataFrame(geometry=faces, crs=template.crs)

    # Track which template polygon each face came from, so every attribute rides
    # along, not just the class (polygonize produces new geometries).
    tree = shapely.STRtree(template.geometry.values)
    pts = shapely.point_on_surface(out.geometry.values)
    face_idx, tmpl_idx = tree.query(pts, predicate="within")
    source_row = np.full(len(out), -1, dtype=np.int64)
    source_row[face_idx] = tmpl_idx
    # A point within a template polygon does not prove the face came from it: it
    # can lie a few cm from an edge the smoothing moved, inside a neighbour. Such a
    # match goes by overlap below, and keeps its face.
    hit = np.flatnonzero(source_row >= 0)
    hface = out.geometry.values[hit]
    share = shapely.area(shapely.intersection(hface, template.geometry.values[source_row[hit]])) / np.maximum(
        shapely.area(hface), 1e-12
    )
    recheck = hit[share < min_overlap]
    source_row[recheck] = -1
    missing = np.flatnonzero(source_row < 0)

    dropped_area = 0.0
    n_dropped = 0
    n_overlap = 0
    if len(missing):
        mface = out.geometry.values[missing]
        fi, ti = tree.query(mface, predicate="intersects")
        inter = shapely.area(shapely.intersection(mface[fi], template.geometry.values[ti]))
        best = pd.DataFrame({"f": fi, "t": ti, "a": inter}).sort_values("a").drop_duplicates("f", keep="last")
        overlap = np.zeros(len(missing))
        overlap[best.f.to_numpy()] = best.a.to_numpy()
        frac = overlap / np.maximum(shapely.area(mface), 1e-12)
        keep = (frac >= min_overlap) | np.isin(missing, recheck)
        best_t = np.full(len(missing), -1)
        best_t[best.f.to_numpy()] = best.t.to_numpy()
        source_row[missing[keep]] = best_t[keep]
        n_overlap = int(keep.sum())
        n_dropped = int((~keep).sum())
        dropped_area = float(shapely.area(mface[~keep]).sum())

    resolved = source_row >= 0
    attrs = template.drop(columns="geometry").iloc[source_row[resolved]].reset_index(drop=True)
    out = gpd.GeoDataFrame(attrs, geometry=out.geometry.values[resolved], crs=template.crs)
    stats = {
        "faces": len(faces),
        "class_by_overlap": n_overlap,
        "point_overruled": len(recheck),
        "dropped_nodata_faces": n_dropped,
        "dropped_nodata_m2": round(dropped_area, 3),
    }
    return out, stats


def taubin(gdf: gpd.GeoDataFrame, iterations: int = 8) -> tuple[gpd.GeoDataFrame, dict]:
    """Taubin smoothing on the interior arcs of an already simplified coverage."""
    if gdf.empty:
        return gdf, {"arcs": 0, "outer_arcs": 0}
    arcs = to_arcs(gdf)
    outer = outer_arc_mask(arcs, gdf)
    smoothed = []
    for arc, is_outer in zip(arcs, outer, strict=True):
        coords = shapely.get_coordinates(arc)
        if is_outer or len(coords) < 3:
            smoothed.append(arc)
            continue
        smoothed.append(shapely.linestrings(taubin_coords(coords, bool(shapely.is_ring(arc)), iterations)))
    out, stats = rebuild(smoothed, gdf)
    stats.update({"arcs": len(arcs), "outer_arcs": int(outer.sum())})
    logger.debug(f"taubin: {stats}")
    return out, stats


def smooth_coverage(
    gdf: gpd.GeoDataFrame,
    segment_length: float,
    tolerance: float,
    iterations: int = 8,
) -> tuple[gpd.GeoDataFrame, dict]:
    """densify -> coverage_simplify -> Taubin. ``iterations <= 0`` stops after VW."""
    if gdf.empty:
        return gdf, {}
    dense = densify(gdf, segment_length)
    simp = coverage_vw(dense, tolerance)
    del dense
    if iterations <= 0:
        return simp, {"method": "coverage_vw"}
    out, stats = taubin(simp, iterations)
    stats["method"] = f"coverage_vw+taubin{iterations}"
    return out, stats


def _first_per_face(fi: np.ndarray, ci: np.ndarray, key: np.ndarray, n: int) -> np.ndarray:
    """For each face, the candidate with the smallest ``key``, ties to the lowest row."""
    owner = np.full(n, -1, dtype=np.int64)
    if len(fi) == 0:
        return owner
    order = np.lexsort((ci, key, fi))
    fi, ci = fi[order], ci[order]
    first = np.r_[True, fi[1:] != fi[:-1]]
    owner[fi[first]] = ci[first]
    return owner


def _edge_owner(faces: np.ndarray, owner: np.ndarray, todo: np.ndarray, priority: np.ndarray) -> np.ndarray:
    """Owner for each face in ``todo`` from the owned faces it shares an edge with.

    Lowest ``priority`` first, then the longest shared edge, then the lowest row;
    -1 where no owned face shares an edge. The faces come from one noded
    arrangement, so a shared edge is the same segments on both sides and a face
    that only meets ``todo`` at a point does not count.
    """
    out = np.full(len(todo), -1, dtype=np.int64)
    owned = np.flatnonzero(owner >= 0)
    if len(todo) == 0 or len(owned) == 0:
        return out
    tree = shapely.STRtree(faces[owned])
    si, oi = tree.query(faces[todo], predicate="intersects")
    shared = shapely.length(shapely.intersection(shapely.boundary(faces[todo[si]]), shapely.boundary(faces[owned[oi]])))
    df = pd.DataFrame({"s": si, "o": owner[owned[oi]], "len": shared})
    df = df[df["len"] > 0].groupby(["s", "o"], as_index=False)["len"].sum()
    if df.empty:
        return out
    df["p"] = priority[df["o"].to_numpy()]
    best = df.sort_values(["s", "p", "len", "o"], ascending=[True, True, False, True]).drop_duplicates("s")
    out[best["s"].to_numpy()] = best["o"].to_numpy()
    return out


def resolve_overlaps(
    gdf: gpd.GeoDataFrame,
    priority: np.ndarray,
    grid_size: float | None = None,
    sliver_m2: float = 1e-3,
    extent=None,
    cut_lines: np.ndarray | None = None,
) -> tuple[gpd.GeoDataFrame, dict]:
    """Make a near-coverage exact: no overlaps, and no sliver gaps.

    Snapping each polygon to a grid on its own, and cutting neighbours
    independently, leaves overlaps and gaps a fraction of a grid cell wide between
    them; a burn layer can also bring overlaps of its own. Noding every boundary
    together (snap-rounded to ``grid_size``) and polygonizing gives one set of
    faces. Each face goes to exactly one polygon and the faces are unioned back per
    polygon, so neighbours share their edges vertex for vertex.

    - A face inside several polygons (an overlap) goes to the one with the highest
      ``priority``, ties to the lowest row. Overlaps narrower than the grid can
      already collapse in the snap-rounding and go to either side.
    - A face inside none is a gap. A sliver (mean width under two grid cells, the
      most two independent snaps can open, or an area under ``sliver_m2``) goes to
      a polygon it shares an edge with: lowest ``priority`` first, so a
      high-priority polygon only takes a gap that has no other neighbour, then the
      longest shared edge. Anything larger is a real hole and stays one.

    ``extent`` (the area the polygons are meant to cover) is noded too, so gaps
    that open onto the outer edge close as well; gaps outside it are never filled.
    ``cut_lines`` (a delivery grid, say) are noded inside ``extent``, so a filled
    gap never straddles one.

    Attributes ride along with their polygon. A polygon left without any face
    (collapsed on the grid, or entirely inside a higher-priority one) is dropped.
    """
    if gdf.empty:
        return gdf, {}
    priority = np.asarray(priority, dtype=np.int64)
    geoms = np.asarray(gdf.geometry.values)
    tol = grid_size if grid_size else 1e-6
    lines = [shapely.boundary(geoms)]
    if extent is not None:
        if grid_size:
            extent = shapely.set_precision(extent, grid_size)
        lines.append(np.asarray([shapely.boundary(extent)], dtype=object))
        if cut_lines is not None:
            lines.append(shapely.intersection(np.asarray(cut_lines), extent))
    noded = shapely.get_parts(shapely.union_all(np.concatenate(lines), grid_size=grid_size))
    noded = noded[shapely.get_dimensions(noded) == 1]
    faces = shapely.get_parts(shapely.polygonize(noded))
    tree = shapely.STRtree(geoms)
    points = shapely.point_on_surface(faces)

    fi, ci = tree.query(points, predicate="within")
    owner = _first_per_face(fi, ci, -priority[ci], len(faces))
    n_overlap = int((np.bincount(fi, minlength=len(faces)) > 1).sum())

    gap = np.flatnonzero(owner < 0)
    if extent is not None:
        shapely.prepare(extent)
        gap = gap[shapely.within(points[gap], extent)]
    area = shapely.area(faces[gap])
    width = 2 * area / np.maximum(shapely.length(faces[gap]), 1e-12)
    sliver = gap[(width < 2 * tol) | (area < sliver_m2)]
    # edge neighbours first; a second pass reaches slivers that only touch
    # slivers filled in the first
    todo = sliver
    for _ in range(2):
        got = _edge_owner(faces, owner, todo, priority)
        owner[todo[got >= 0]] = got[got >= 0]
        todo = todo[got < 0]
    if len(todo):
        fi, ci = tree.query(faces[todo], predicate="dwithin", distance=tol)
        owner[todo] = _first_per_face(fi, ci, priority[ci], len(todo))
    n_filled = int((owner[sliver] >= 0).sum())

    keep = np.flatnonzero(owner >= 0)
    keep = keep[np.argsort(owner[keep], kind="stable")]
    rows = owner[keep]
    starts = np.flatnonzero(np.r_[True, np.diff(rows) != 0]) if len(rows) else rows
    ends = np.r_[starts[1:], len(rows)] if len(rows) else rows
    merged = np.empty(len(starts), dtype=object)
    for k, (s, e) in enumerate(zip(starts, ends, strict=True)):
        part = faces[keep[s:e]]
        merged[k] = part[0] if e - s == 1 else shapely.coverage_union_all(part)
    # where a polygon's faces close around a point, coverage_union can return one
    # self-touching ring; make_valid rebuilds it without moving any vertex
    invalid = np.flatnonzero(~shapely.is_valid(merged)) if len(merged) else merged
    if len(invalid):
        merged[invalid] = shapely.make_valid(merged[invalid])
    attrs = gdf.drop(columns=gdf.geometry.name).iloc[rows[starts]]
    out = polygon_parts(merged, attrs, gdf.crs)
    stats = {
        "faces": len(faces),
        "overlap_faces": n_overlap,
        "gap_faces": len(gap),
        "slivers_filled": n_filled,
        "slivers_without_edge_neighbour": len(todo),
        "holes_kept": len(gap) - len(sliver),
        "polygons_without_faces": len(gdf) - len(starts),
    }
    return out, stats
