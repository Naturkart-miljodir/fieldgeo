"""LM variables (VM, KI, UF, SV) for a delivered hovedtype map: rules and choices.

The LM model (fjell) predicts four ordinal NiN "lokale miljøvariabler" as
level probabilities. Its levels are chosen per polygon (or per pixel, see
:mod:`naturkart.postprocess.lm_subpolygons`) under the polygon's hovedtype and
bioklimatic zone:

1. levels not allowed for the hovedtype and zone are removed
   (:class:`LMRules`: bioklim rules CSV + hovedtype implications of the label
   recipe), the rest renormalised;
2. SV is chosen first (UF does not apply where SV is not 0); VM, KI and UF
   are chosen jointly as the most probable allowed combination, so forbidden
   level pairs (e.g. VM bc with UF fg) are never delivered.

Codes are the level indices of the recipe (e.g. UF 0 = bc, 1 = de, 2 = fg,
3 = h). A value decided by a rule alone is delivered even where the model has
no pixels; otherwise a polygon without model pixels gets no value.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from fnmatch import fnmatch
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
import shapely
import yaml
from loguru import logger
from rasterio.enums import Resampling
from rasterio.features import rasterize
from rasterio.windows import from_bounds

VARIABLES = ("LM-VM", "LM-KI", "LM-UF", "LM-SV")
JOINT = ("LM-VM", "LM-KI", "LM-UF")  # chosen together (pair rules)
RASTER_KEY = {v: f"lm_{v[3:].lower()}_pred_raw" for v in VARIABLES}
NODATA = 255
# bioklim raster value -> RM-SO trinn; the rules CSV groups a-c as "MB+"
ZONE_TRINN = {1: "a", 2: "b", 3: "c", 4: "d", 5: "e", 6: "f", 7: "g"}
ZONE_GROUP = {
    "a": "MB+",
    "b": "MB+",
    "c": "MB+",
    "d": "NB",
    "e": "LA",
    "f": "MA",
    "g": "HA",
}
# nkf_lm-<v>_metode: why the delivered value (or its absence) is what it is
METHOD_MODEL = "NKF_LM_modell_uendret"
METHOD_HOVEDTYPE = "NKF_LM_fastsatt_av_hovedtype"
METHOD_BIOKLIM = "NKF_LM_fastsatt_av_bioklimsone"
METHOD_DROPPED_SV = "NKF_LM_utelatt_fordi_LM-SV_ikke_er_0"
METHOD_NO_DATA = "NKF_LM_utelatt_mangler_modelldata"
# model choice replaced; reasons joined with "_og_" in this order
# (minsteareal: LM sub-polygons only, smoothing / minimum area)
CHANGED_BY = ("hovedtype", "bioklimsone", "ugyldig_LM-kombinasjon", "minsteareal")
# nkf_lm_sannsynlighet_metode: whether _sannsynlighet includes the hovedtype
# uncertainty (model hovedtype) or takes the hovedtype as given (burned in)
PROB_WITH_HOVEDTYPE = "NKF_LM_sannsynlighet_inkluderer_hovedtypeusikkerhet"
PROB_WITHOUT_HOVEDTYPE = "NKF_LM_sannsynlighet_uten_hovedtypeusikkerhet"


def changed_method(reasons: tuple[str, ...]) -> str:
    """e.g. ("hovedtype", "bioklimsone") -> NKF_LM_modell_endret_av_hovedtype_og_bioklimsone"""
    return "NKF_LM_modell_endret_av_" + "_og_".join(reasons)


def method_codes(
    value: np.ndarray,
    delivered: np.ndarray,
    applicable: np.ndarray,
    dropped_sv: np.ndarray,
    fixed_ht: np.ndarray,
    fixed_zone: np.ndarray,
    model: np.ndarray,
    best_ht: np.ndarray,
    best_zone: np.ndarray,
    best_combo: np.ndarray | None = None,
) -> np.ndarray:
    """``_metode`` per polygon. ``model``: the model's own choice; ``best_ht``
    / ``best_zone``: the best level under the hovedtype rules alone / with the
    zone rules added; ``best_combo``: with the LM combination rules added
    (default ``value``); ``value``: delivered (for sub-polygons after
    smoothing and the minimum area). A step that changes the choice names a
    reason."""
    if best_combo is None:
        best_combo = value
    out = np.full(len(value), None, dtype=object)
    chosen = delivered & ~fixed_ht & ~fixed_zone
    steps = (
        best_ht != model,
        best_zone != best_ht,
        best_combo != best_zone,
        value != best_combo,
    )
    for i in np.flatnonzero(chosen):
        if value[i] == model[i]:
            out[i] = METHOD_MODEL
        else:
            out[i] = changed_method(tuple(r for r, s in zip(CHANGED_BY, steps, strict=True) if s[i]))
    out[delivered & fixed_zone] = METHOD_BIOKLIM
    out[delivered & fixed_ht] = METHOD_HOVEDTYPE
    out[applicable & ~delivered] = METHOD_NO_DATA
    out[dropped_sv] = METHOD_DROPPED_SV
    return out


def _best(p: np.ndarray, mask: np.ndarray) -> np.ndarray:
    return np.where(mask, np.nan_to_num(p), -1.0).argmax(axis=1)


def column(variable: str, suffix: str = "") -> str:
    """Delivery column name, e.g. ``LM-UF`` -> ``nkf_lm-uf`` (+ suffix)."""
    return f"nkf_{variable.lower()}{suffix}"


def _level_name(level) -> str:
    """Recipe level (list of trinn letters, or 'd|e|y') -> name, e.g. 'dey'."""
    if isinstance(level, list):
        return "".join(str(x) for x in level)
    return str(level).replace("|", "")


@dataclass
class LMRules:
    """Allowed LM levels per (hovedtype, zone) from the rules CSV and recipe yaml.

    - Hovedtypes outside the CSV's ``hovedtype_zone`` matrix (e.g. NA-F, the
      NA-TM/TN/TO burn types) have no LM at all.
    - A merged code (``NA-TE03+NA-TE08``) allows what any of its parts allows,
      unless the CSV has rows for the merged code itself (then those apply).
    - Open CSV cells (empty ``allowed``) are allowed.
    - Without a zone, only zone ``*`` rules and the recipe implications apply.
    """

    levels: dict[str, list[str]]
    not_applicable: dict[str, list[str]]
    implied: dict[str, dict[str, list[str]]]
    forbidden: dict[tuple[str, str, str], set[str]]  # (ht, var, zone) -> levels
    zone_allowed: dict[tuple[str, str], float]  # (ht, zone group) -> 1/0/nan
    hovedtypes: set[str]
    pairs: list[tuple[str, str, str, str]]  # (var_a, level_a, var_b, level_b)
    _cache: dict = field(default_factory=dict, repr=False)

    @classmethod
    def load(cls, rules_csv: Path, recipe_yaml: Path) -> LMRules:
        with Path(recipe_yaml).open() as f:
            variables = yaml.safe_load(f)["target"]["variables"]
        levels = {v: [_level_name(lv) for lv in variables[v]["levels"]] for v in VARIABLES}
        not_applicable = {v: variables[v].get("not_applicable_to", []) for v in VARIABLES}
        implied = {
            v: {_level_name(k): p for k, p in variables[v].get("implied_by_hovedtype", {}).items()} for v in VARIABLES
        }
        for v in VARIABLES:
            for lvl in implied[v]:
                if lvl not in levels[v]:
                    raise ValueError(f"{v}: implied level {lvl!r} not in {levels[v]}")

        df = pd.read_csv(rules_csv, dtype={"level": str})
        hz = df[df.matrix == "hovedtype_zone"]
        zone_allowed = {(r.hovedtype, r.zone): r.allowed for r in hz.itertuples()}
        forbidden: dict[tuple[str, str, str], set[str]] = {}
        for r in df[(df.matrix == "lm_given_hovedtype_zone") & (df.allowed == 0)].itertuples():
            if r.level not in levels[r.variabel]:
                raise ValueError(f"{r.variabel}: rules level {r.level!r} not in {levels[r.variabel]}")
            forbidden.setdefault((r.hovedtype, r.variabel, r.zone), set()).add(r.level)
        pairs = []
        for r in df[(df.matrix == "lm_pair") & (df.allowed == 0)].itertuples():
            (va, vb), (la, lb) = r.variabel.split("|"), r.level.split("|")
            if va not in JOINT or vb not in JOINT:
                raise ValueError(f"pair rule {r.variabel} outside {JOINT}")
            pairs.append((va, la, vb, lb))
        return cls(
            levels=levels,
            not_applicable=not_applicable,
            implied=implied,
            forbidden=forbidden,
            zone_allowed=zone_allowed,
            hovedtypes=set(hz.hovedtype),
            pairs=pairs,
        )

    def _components(self, nin_kode) -> list[str] | None:
        if not isinstance(nin_kode, str):
            return None
        parts = [p.strip() for p in nin_kode.split("+")]
        if "+".join(parts) in self.hovedtypes:
            return ["+".join(parts)]
        return parts if all(p in self.hovedtypes for p in parts) else None

    def _allowed_one(self, ht: str, group: str | None) -> dict[str, np.ndarray | None]:
        out: dict[str, np.ndarray | None] = {}
        for v, lv in self.levels.items():
            if any(fnmatch(ht, p) for p in self.not_applicable[v]):
                out[v] = None
                continue
            a = np.ones(len(lv), bool)
            for lvl, pats in self.implied[v].items():
                if any(fnmatch(ht, p) for p in pats):
                    a = np.array([x == lvl for x in lv])
            for zone in ("*", group):
                for lvl in self.forbidden.get((ht, v, zone), ()):
                    a[lv.index(lvl)] = False
            if not a.any():
                raise ValueError(f"no {v} level allowed for {ht} in zone {group}")
            out[v] = a
        return out

    def allowed(self, nin_kode, zone: str | None) -> dict[str, np.ndarray | None] | None:
        """Allowed-level mask per variable (None = variable does not apply);
        None overall when the hovedtype has no LM. ``zone`` is an RM-SO trinn
        letter a-g, or None when unknown."""
        key = (nin_kode, zone)
        if key not in self._cache:
            comps = self._components(nin_kode)
            if comps is None:
                self._cache[key] = None
            else:
                group = ZONE_GROUP.get(zone) if zone else None
                res: dict[str, np.ndarray | None] = dict.fromkeys(VARIABLES)
                for ht in comps:
                    for v, a in self._allowed_one(ht, group).items():
                        if a is not None:
                            res[v] = a if res[v] is None else res[v] | a
                self._cache[key] = res
        return self._cache[key]

    def zone_conflict(self, nin_kode, zone: str | None) -> bool | None:
        """True when every part of the hovedtype is forbidden in the zone."""
        comps = self._components(nin_kode)
        if comps is None or not zone:
            return None
        group = ZONE_GROUP[zone]
        return all(self.zone_allowed.get((ht, group)) == 0 for ht in comps)

    def lookup_table(self, nin_kodes) -> pd.DataFrame:
        """The delivered rules table: allowed codes per (nin_kode, RM-SO, variable)."""
        rows = []
        for kode in sorted(k for k in set(nin_kodes) if self._components(k)):
            for zone in [*ZONE_TRINN.values(), None]:
                allowed = self.allowed(kode, zone)
                for v in VARIABLES:
                    a = allowed[v]
                    rows.append(
                        {
                            "nin_kode": kode,
                            "nkf_rm-so": zone,
                            "variabel": column(v),
                            "tillatte_koder": None if a is None else ",".join(str(i) for i in np.flatnonzero(a)),
                        }
                    )
        return pd.DataFrame(rows)

    def code_lists(self) -> pd.DataFrame:
        return pd.DataFrame(
            [
                {"kodeliste": f"k_{column(v)}", "kode": i, "trinn": lvl}
                for v in VARIABLES
                for i, lvl in enumerate(self.levels[v])
            ]
        )


class MergedLMRules:
    """:class:`LMRules` with adjacent levels merged into coarser ones (e.g. a
    conservative delivery). A merged level is allowed where any of its parts
    is; a pair of merged levels is forbidden only where every pair of their
    parts is. ``merge`` maps a variable to groups of its level names, e.g.
    ``{"LM-SV": [["ab", "cd"]]}`` -> SV levels 0, abcd, efg, y."""

    def __init__(self, fine: LMRules, merge: dict[str, list[list[str]]]):
        self.fine = fine
        self.groups: dict[str, list[list[int]]] = {}
        self.levels: dict[str, list[str]] = {}
        for v, lv in fine.levels.items():
            head = list(range(len(lv)))
            for names in merge.get(v, []):
                idx = sorted(lv.index(x) for x in names)
                if idx != list(range(idx[0], idx[-1] + 1)):
                    raise ValueError(f"{v}: can only merge adjacent levels, got {names}")
                for i in idx:
                    head[i] = idx[0]
            self.groups[v] = [[i for i in range(len(lv)) if head[i] == h] for h in sorted(set(head))]
            self.levels[v] = ["".join(lv[i] for i in g) for g in self.groups[v]]
        self._cache: dict = {}
        fine_pairs = set(fine.pairs)
        self.pairs = []
        for va, vb in {(p[0], p[2]) for p in fine.pairs}:
            for ga, na in zip(self.groups[va], self.levels[va], strict=True):
                for gb, nb in zip(self.groups[vb], self.levels[vb], strict=True):
                    if all((va, fine.levels[va][a], vb, fine.levels[vb][b]) in fine_pairs for a in ga for b in gb):
                        self.pairs.append((va, na, vb, nb))

    def merge_probs(self, probs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """(N, k_fine) -> (N, k_merged) by summing the parts."""
        return {v: np.stack([p[:, g].sum(axis=1) for g in self.groups[v]], axis=1) for v, p in probs.items()}

    def _components(self, nin_kode):
        return self.fine._components(nin_kode)

    def allowed(self, nin_kode, zone):
        key = (nin_kode, zone)
        if key not in self._cache:
            a = self.fine.allowed(nin_kode, zone)
            self._cache[key] = (
                None
                if a is None
                else {v: None if m is None else np.array([m[g].any() for g in self.groups[v]]) for v, m in a.items()}
            )
        return self._cache[key]

    def zone_conflict(self, nin_kode, zone):
        return self.fine.zone_conflict(nin_kode, zone)

    lookup_table = LMRules.lookup_table
    code_lists = LMRules.code_lists


def _nullable_int(values: np.ndarray, valid: np.ndarray) -> pd.arrays.IntegerArray:
    return pd.arrays.IntegerArray(np.asarray(values).astype(np.int16), ~np.asarray(valid))


def decide(
    probs: dict[str, np.ndarray],
    allowed: dict[str, np.ndarray],
    applicable: dict[str, np.ndarray],
    allowed_ht: dict[str, np.ndarray],
    rules: LMRules,
) -> pd.DataFrame:
    """Choose one level per variable for N polygons.

    ``probs[v]``: (N, k) mean probabilities, NaN rows where the polygon has no
    model pixels. ``allowed[v]`` / ``allowed_ht[v]``: (N, k) masks with and
    without the zone rules (the latter also explains changes in ``_metode``).
    ``applicable[v]``: (N,) whether the variable applies at all.
    """
    n = len(next(iter(probs.values())))
    has = ~np.isnan(probs[VARIABLES[0]]).any(axis=1)
    applicable_in = applicable
    applicable = {v: a.copy() for v, a in applicable.items()}

    def masked(v: str) -> np.ndarray:
        # no pixels: uniform over the allowed levels, so only a single allowed
        # level comes out as a confident choice; 1e-6 keeps an allowed level
        # that rounded to 0 % in the uint8 raster choosable
        p = np.where(has[:, None], probs[v], 1.0)
        p = (p + 1e-6) * allowed[v]
        s = p.sum(axis=1, keepdims=True)
        first = np.zeros_like(p)
        first[:, 0] = 1.0
        return np.where(s > 0, p / np.where(s > 0, s, 1), first)

    q = {v: masked(v) for v in VARIABLES}
    choice = {"LM-SV": q["LM-SV"].argmax(axis=1)}
    sv0 = rules.levels["LM-SV"].index("0")
    sv_delivered = applicable["LM-SV"] & (has | (allowed["LM-SV"].sum(axis=1) == 1))
    applicable["LM-UF"] &= ~(sv_delivered & (choice["LM-SV"] != sv0))

    shape = tuple(len(rules.levels[v]) for v in JOINT)
    joint = q["LM-VM"][:, :, None, None] * q["LM-KI"][:, None, :, None] * q["LM-UF"][:, None, None, :]
    for va, la, vb, lb in rules.pairs:
        both = applicable[va] & applicable[vb]
        sl: list = [slice(None)] * 4
        sl[1 + JOINT.index(va)] = rules.levels[va].index(la)
        sl[1 + JOINT.index(vb)] = rules.levels[vb].index(lb)
        joint[tuple(sl)] *= (~both)[:, None]
    flat = joint.reshape(n, -1)
    dead = flat.sum(axis=1) == 0
    if dead.any():
        logger.warning(f"{int(dead.sum())} polygons with no allowed VM/KI/UF combination")
    idx = np.unravel_index(flat.argmax(axis=1), shape)
    for i, v in enumerate(JOINT):
        choice[v] = np.where(dead, q[v].argmax(axis=1), idx[i])

    out = {}
    rows = np.arange(n)
    for v in VARIABLES:
        n_allowed = allowed[v].sum(axis=1)
        deliver = applicable[v] & (has | (n_allowed == 1))
        modell = np.nan_to_num(probs[v]).argmax(axis=1)
        out[column(v)] = _nullable_int(choice[v], deliver)
        out[column(v, "_metode")] = method_codes(
            choice[v],
            deliver,
            applicable_in[v],
            applicable_in[v] & ~applicable[v],
            allowed_ht[v].sum(axis=1) == 1,
            n_allowed == 1,
            modell,
            _best(probs[v], allowed_ht[v]),
            _best(probs[v], allowed[v]),
        )
        out[column(v, "_modell")] = _nullable_int(modell, applicable_in[v] & has)
        prob = np.round(q[v][rows, choice[v]], 3)
        out[column(v, "_sannsynlighet")] = np.where(deliver & has, prob, np.nan)
    return pd.DataFrame(out)


def scale_probs(p: np.ndarray, t: float) -> np.ndarray:
    """Temperature scaling of probability vectors (last axis): p^(1/T),
    renormalised (= softmax(log p / T)). NaN rows stay NaN."""
    x = np.power(np.clip(p, 1e-9, None), 1.0 / t)
    return x / x.sum(axis=-1, keepdims=True)


def lm_level_probs(rules: LMRules, kode, zone, p: dict[str, np.ndarray]) -> dict:
    """P(level | hovedtype, zone) per variable as delivered: masked and
    renormalised LM probabilities, VM/KI/UF jointly under the pair rules, UF
    only where SV is 0. The last entry of each vector is "no value"."""
    a = rules.allowed(kode, zone)
    out = {v: np.zeros(len(rules.levels[v]) + 1) for v in VARIABLES}
    if a is None:
        for v in VARIABLES:
            out[v][-1] = 1.0
        return out
    q, app = {}, {}
    for v in VARIABLES:
        app[v] = a[v] is not None
        if app[v]:
            x = (np.nan_to_num(p[v]) + 1e-6) * a[v]
            q[v] = x / x.sum()
        else:
            q[v] = np.eye(len(rules.levels[v]))[0]
    joint = q["LM-VM"][:, None, None] * q["LM-KI"][None, :, None] * q["LM-UF"][None, None, :]
    for va, la, vb, lb in rules.pairs:
        if app[va] and app[vb]:
            sl: list = [slice(None)] * 3
            sl[JOINT.index(va)] = rules.levels[va].index(la)
            sl[JOINT.index(vb)] = rules.levels[vb].index(lb)
            joint[tuple(sl)] = 0.0
    joint = joint / joint.sum()
    marg = {
        "LM-VM": joint.sum(axis=(1, 2)),
        "LM-KI": joint.sum(axis=(0, 2)),
        "LM-UF": joint.sum(axis=(0, 1)),
        "LM-SV": q["LM-SV"],
    }
    p_sv0 = q["LM-SV"][rules.levels["LM-SV"].index("0")] if app["LM-SV"] else 1.0
    for v in VARIABLES:
        if not app[v]:
            out[v][-1] = 1.0
            continue
        share = p_sv0 if v == "LM-UF" else 1.0
        out[v][:-1] = marg[v] * share
        out[v][-1] = 1.0 - share
    return out


@dataclass
class CombinedProb:
    """Delivered probability that includes the hovedtype uncertainty:
    P(level) = sum_h P(h) * P(level | h, zone), both inputs temperature scaled
    (``temperatures``: "hovedtype" and one per LM variable, fitted on the
    validation split). P(h) is read from the polygon columns ``p_<class>``
    (percent); where ``source_column`` is not ``model_source`` (e.g. burned-in
    grunnkart) the delivered hovedtype is taken as given."""

    classes: list[str]
    temperatures: dict[str, float]
    source_column: str = "metode_klassifisering"
    model_source: str = "predikert"

    def hovedtype_probs(self, gdf: pd.DataFrame) -> np.ndarray:
        """(N, n_classes) P(h) per row, 0-1; NaN rows where the hovedtype is given."""
        cols = [f"p_{c}" for c in self.classes]
        p = gdf[cols].astype("Float64").to_numpy(float, na_value=np.nan) / 100.0
        given = (gdf[self.source_column].to_numpy() != self.model_source) | ~(np.nan_to_num(p).sum(axis=1) > 0)
        p[given] = np.nan
        return p

    def level_probs(self, rules: LMRules, p_ht, kodes, zones, lm_probs) -> dict:
        """(N, k + 1) combined probability per variable; last column = no value."""
        p_ht = scale_probs(p_ht, self.temperatures["hovedtype"])
        lm = {v: scale_probs(lm_probs[v], self.temperatures[v]) for v in VARIABLES}
        n = len(kodes)
        out = {v: np.zeros((n, len(rules.levels[v]) + 1)) for v in VARIABLES}
        for i in range(n):
            p = {v: lm[v][i] for v in VARIABLES}
            if np.isnan(p_ht[i]).any():
                weights = [(kodes[i], 1.0)]
            else:
                weights = [(h, w) for h, w in zip(self.classes, p_ht[i], strict=True) if w >= 1e-4]
            for h, w in weights:
                d = lm_level_probs(rules, h, zones[i], p)
                for v in VARIABLES:
                    out[v][i] += w * d[v]
        for v in VARIABLES:
            out[v] /= out[v].sum(axis=1, keepdims=True)
        return out


def pool_rows(values: np.ndarray, inv: np.ndarray, m: int, weights: np.ndarray) -> np.ndarray:
    """(N, C) -> (m, C) weighted mean per group (``inv`` = group index per
    row); rows with NaN are left out, groups without valid rows are NaN."""
    w = np.where(np.isnan(values).any(axis=1), 0.0, weights)
    tot = np.bincount(inv, weights=w, minlength=m)
    s = np.stack(
        [np.bincount(inv, weights=np.nan_to_num(values[:, c]) * w, minlength=m) for c in range(values.shape[1])],
        axis=1,
    )
    return np.where(tot[:, None] > 0, s / np.where(tot > 0, tot, 1)[:, None], np.nan)


# ------------------------------------------------------------------ LM rasters
# variable -> (raster path, its bands, 1-based)
LMRasters = dict[str, tuple[str, tuple[int, ...]]]


def band_names(levels: dict[str, list[str]]) -> list[str]:
    """Band descriptions of the LM probability raster in band order, e.g.
    ``LM-VM_0a``."""
    return [f"{v}_{lvl}" for v in VARIABLES for lvl in levels[v]]


def lm_rasters(path: Path, levels: dict[str, list[str]]) -> LMRasters:
    """The bands of each LM variable: ``path`` is the LM probability raster
    (% 0-100, 255 = no data) with one band per variable and level, in the
    order of :func:`band_names` (checked against the band descriptions where
    the raster has them), or a directory with one ``*lm_<v>_pred_raw.tif`` (or
    ``.vrt``) per variable."""
    path = Path(path)
    if path.is_dir():
        out = {}
        for v, key in RASTER_KEY.items():
            hits = sorted(h for ext in ("tif", "vrt") for h in path.glob(f"*{key}.{ext}"))
            if len(hits) != 1:
                raise FileNotFoundError(f"expected one *{key}.tif or .vrt in {path}, found {len(hits)}")
            with rasterio.open(hits[0]) as src:
                count = src.count
            if count != len(levels[v]):
                raise ValueError(f"{hits[0]}: {count} bands, {v} has {levels[v]}")
            out[v] = (str(hits[0].resolve()), tuple(range(1, count + 1)))
        return out
    names = band_names(levels)
    with rasterio.open(path) as src:
        count, desc = src.count, list(src.descriptions)
    if count != len(names):
        raise ValueError(f"{path}: {count} bands, expected {len(names)} ({names})")
    if all(desc) and desc != names:
        raise ValueError(f"{path}: bands {desc}, expected {names}")
    out, first = {}, 1
    for v in VARIABLES:
        k = len(levels[v])
        out[v] = (str(path.resolve()), tuple(range(first, first + k)))
        first += k
    return out


def grid_raster(rasters: LMRasters) -> str:
    """The raster whose grid the LM steps work on (all LM bands share it)."""
    return next(iter(rasters.values()))[0]


def read_lm(rasters: LMRasters, window) -> dict[str, np.ndarray]:
    """(k, H, W) float32 probabilities 0-1 per variable in ``window`` (may
    reach past the raster), NaN where the model has no data. Bands of one
    file are read together."""
    by_path: dict[str, list[str]] = {}
    for v, (path, _) in rasters.items():
        by_path.setdefault(path, []).append(v)
    out = {}
    for path, variables in by_path.items():
        bands = [b for v in variables for b in rasters[v][1]]
        with rasterio.open(path) as src:
            data = src.read(bands, window=window, boundless=True, fill_value=NODATA)
        i = 0
        for v in variables:
            d = data[i : i + len(rasters[v][1])]
            i += len(rasters[v][1])
            out[v] = np.where(d[0] != NODATA, d / 100.0, np.nan).astype(np.float32)
    return {v: out[v] for v in rasters}


# ---------------------------------------------------------------- bioklim zone
def _pixel_labels(geoms: np.ndarray, grid: str, bounds) -> tuple:
    """Polygon index + 1 per pixel of the ``grid`` raster within ``bounds``
    (0 = none), plus the interior-point pixel of each polygon too thin to own
    a pixel centre (extra ids, rows, cols)."""
    with rasterio.open(grid) as src:
        win = from_bounds(*bounds, transform=src.transform).round_offsets().round_lengths()
        transform = rasterio.windows.transform(win, src.transform)
    shape = (int(win.height), int(win.width))
    n = len(geoms)
    labels = rasterize(
        zip(geoms, range(1, n + 1), strict=True),
        out_shape=shape,
        transform=transform,
        fill=0,
        dtype="int32",
    )
    # polygons too thin to own a pixel centre: take the pixel at an interior point
    counts = np.bincount(labels.ravel(), minlength=n + 1)
    missing = np.flatnonzero(counts[1:] == 0)
    rr = cc = np.zeros(0, int)
    if missing.size:
        pts = shapely.point_on_surface(geoms[missing])
        rr, cc = rasterio.transform.rowcol(transform, shapely.get_x(pts), shapely.get_y(pts))
        rr, cc = np.atleast_1d(np.asarray(rr, int)), np.atleast_1d(np.asarray(cc, int))
    inside = (rr >= 0) & (rr < shape[0]) & (cc >= 0) & (cc < shape[1])
    extra = (missing[inside] + 1, rr[inside], cc[inside])
    return labels, extra


def zone_histograms(geoms: np.ndarray, grid: str, bioklim: str, bounds) -> np.ndarray:
    """(N, 7) bioklim zone (1-7 = RM-SO a-g) pixel counts per polygon, on the
    pixel grid of the ``grid`` raster (the LM raster) within ``bounds``."""
    labels, (extra_ids, extra_r, extra_c) = _pixel_labels(geoms, grid, bounds)
    n = len(geoms)
    with rasterio.open(bioklim) as src:
        zwin = from_bounds(*bounds, transform=src.transform)
        zone_px = src.read(
            1,
            window=zwin,
            out_shape=labels.shape,
            resampling=Resampling.nearest,
            boundless=True,
            fill_value=0,
        ).astype(np.int64)
    zone_px[zone_px > 7] = 0
    hist = np.bincount((labels * 8 + zone_px).ravel(), minlength=(n + 1) * 8).reshape(n + 1, 8)
    np.add.at(hist, (extra_ids, zone_px[extra_r, extra_c]), 1)
    return hist[1:, 1:]  # drop the background row and zone 0 (nodata)


def majority_zone(hist: np.ndarray) -> np.ndarray:
    """(N, 7) zone pixel counts -> bioklim value 1-7 per row, 0 without pixels."""
    return np.where(hist.sum(axis=1) > 0, hist.argmax(axis=1) + 1, 0)


def allowed_arrays(rules: LMRules, kodes: list, zones: list) -> tuple:
    """(allowed, applicable, allowed_ht) per variable for N polygons, as
    :func:`decide` takes them (``zones``: RM-SO trinn letter or None)."""
    n = len(kodes)
    allowed = {v: np.zeros((n, len(rules.levels[v])), bool) for v in VARIABLES}
    allowed_ht = {v: np.zeros_like(allowed[v]) for v in VARIABLES}
    applicable = {v: np.zeros(n, bool) for v in VARIABLES}
    for i, (kode, z) in enumerate(zip(kodes, zones, strict=True)):
        a, a_ht = rules.allowed(kode, z), rules.allowed(kode, None)
        if a is None:
            continue
        for v in VARIABLES:
            if a[v] is not None:
                allowed[v][i], allowed_ht[v][i], applicable[v][i] = a[v], a_ht[v], True
    return allowed, applicable, allowed_ht
