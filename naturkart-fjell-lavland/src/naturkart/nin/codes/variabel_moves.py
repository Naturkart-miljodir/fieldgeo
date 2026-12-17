"""Moving a registered grunntype or KLE along one lokal miljøvariabel (LM) axis.

The grunntyper and the KLEs of each scale of a hovedtype form a grid over their variabler: NA-TC08 snøleie's M005
KLEs cross LM-SV (ab, cd, ef, g) with LM-KA (bc, def, ghi). When a review answers that a polygon's LM-SV is ``cd``,
its code moves to the codes of the same family (the grunntyper, or the KLEs of one scale) whose LM-SV trinn lie
within ``cd`` and whose trinn of every other variabel overlap the code's own. Several targets are joined with ``|``
("one of these"), as in ``nin3_kle``: TC08-M005-07 answered ``cd`` becomes ``TC08-M005-04|TC08-M005-05``.
"""

from __future__ import annotations

from functools import cache

from naturkart.nin.codes.lookup_tables import load_nin3_hierarchy

TypeTrinn = dict[str, frozenset[str]]


@cache
def _type_table() -> tuple[dict[str, TypeTrinn], dict[str, str], dict[str, tuple[str, ...]]]:
    """(code -> variabel -> registered verdier, code -> name, code -> its family) for every grunntype and KLE,
    keyed by the short codes of ``nin3_grunntype`` / ``nin3_kle`` (``TC08-01``, ``TC08-M005-07``)."""
    trinn: dict[str, TypeTrinn] = {}
    names: dict[str, str] = {}
    family: dict[str, tuple[str, ...]] = {}
    for htg in load_nin3_hierarchy().values():
        for ht in htg.get("hovedtyper", {}).values():
            for section in ht.get("grunntyper_and_kle", {}).values():
                for code, entry in section.items():
                    trinn[code] = {
                        variabel: frozenset(t.rsplit("_", 1)[1] for t in vt.get("registered_trinn", []))
                        for variabel, vt in entry.get("variabeltrinn", {}).items()
                    }
                    names[code] = entry.get("long_name") or ""
                    family[code] = tuple(section)
    return trinn, names, family


def type_name(code: str) -> str:
    """Name of a (possibly ``|``-joined) grunntype or KLE code, the parts' names joined with ``" | "``."""
    _, names, _ = _type_table()
    return " | ".join(names.get(part, "") for part in code.split("|"))


def type_trinn(code: str) -> TypeTrinn:
    """Registered verdier per variabel of a (possibly ``|``-joined) grunntype or KLE code; unknown parts add none."""
    trinn, _, _ = _type_table()
    out: dict[str, set[str]] = {}
    for part in code.split("|"):
        for variabel, verdier in trinn.get(part.strip(), {}).items():
            out.setdefault(variabel, set()).update(verdier)
    return {variabel: frozenset(v) for variabel, v in out.items()}


def move_along_variabel(code: str, variabel: str, reviewed: frozenset[str]) -> str | None:
    """The code(s) ``code`` becomes when its ``variabel`` is answered as ``reviewed`` (a set of verdier).

    Returns ``code`` itself when its trinn already lie within ``reviewed`` (the answer confirms it), and None when
    no code of its family fits, the code is unknown or it does not register the variabel."""
    trinn, _, family = _type_table()
    parts = [p.strip() for p in code.split("|") if p.strip()]
    if not parts or any(p not in trinn for p in parts):
        return None
    source = type_trinn(code)
    own = source.get(variabel)
    if not own:
        return None
    if own <= reviewed:
        return code

    def compatible(candidate: str) -> bool:
        return all(
            not trinn[candidate].get(var) or trinn[candidate][var] & verdier
            for var, verdier in source.items()
            if var != variabel and verdier
        )

    members = dict.fromkeys(c for p in parts for c in family[p])
    targets = [c for c in members if trinn[c].get(variabel) and trinn[c][variabel] <= reviewed and compatible(c)]
    return "|".join(targets) if targets else None
