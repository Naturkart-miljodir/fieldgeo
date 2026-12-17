"""Parsing and validation of recorded NiN variabel trinn (LM/AD/RM/SA).

Raw datasets record variabel values as a run of trinn characters, optionally
followed by a human-readable label: ``"ab"``, ``"0abcde"``, ``"abc_Frisk"``.
Each character is one trinn on that variabel's ordinal scale.

This module turns those into a single self-describing column value::

    LM-KI_0|LM-KI_a;LM-SV_a|LM-SV_b;LM-UF_c

Only values that exist in the pinned variabel definitions are kept — anything
else is dropped and reported, so stored data is valid by construction.

Separators follow the package-wide convention: ``|`` means "one of these" —
a run like ``uf="ab"`` says the value lies somewhere in a–b, not that every
trinn was independently observed — while ``;`` separates different variables,
which were all recorded.
"""

from __future__ import annotations

import re
from functools import lru_cache

from naturkart.nin.codes.lookup_tables import (
    load_nin3_variabel_definitions,
    load_nin23_variabel_conversion,
)

VARIABEL_SEPARATOR = ";"
TRINN_SEPARATOR = "|"

NIN23_FORMATS = ("hovedtype_trinn", "lkm_basistrinn")

# "T4-VM_1" — hovedtype-prefixed, numeric hovedtypetilpasset trinn
_HOVEDTYPE_TRINN_PATTERN = re.compile(r"^[A-ZÆØÅ0-9]+-[A-ZÆØÅ0-9]+_.+$")
# "LKMKI_a" — LKM-prefixed variabel with a basistrinn value
_LKM_BASISTRINN_PATTERN = re.compile(r"^LKM([A-ZÆØÅ0-9]+)_(.+)$")


@lru_cache(maxsize=1)
def _trinn_domains() -> dict[str, dict[str, tuple[str, int]]]:
    """variabel -> verdi -> (full trinn code, sort order).

    e.g. ``{"LM-UF": {"a": ("LM-UF_a", 0), ...}}``
    """
    definitions = load_nin3_variabel_definitions()
    return {
        variabel: {trinn["verdi"]: (trinn["kode"], trinn["order"]) for trinn in entry.get("trinn", [])}
        for variabel, entry in definitions.items()
    }


def known_variabler() -> set[str]:
    """Every variabel code the pinned definitions describe."""
    return set(_trinn_domains())


def parse_value(raw: object, variabel: str) -> tuple[list[str], list[str]]:
    """Split one recorded value into trinn codes for a single variabel.

    Args:
        raw: The recorded value, e.g. ``"abc_Frisk"``. Anything empty or
            null-ish yields no trinn.
        variabel: The variabel the column holds, e.g. ``"LM-UF"``.

    Returns:
        ``(trinn_codes, dropped)`` — trinn_codes ordered by the variabel's own
        scale, dropped listing characters absent from the definitions.

    Raises:
        KeyError: If ``variabel`` is not in the pinned definitions.
    """
    domain = _trinn_domains()[variabel]

    if raw is None:
        return [], []
    text = str(raw).strip()
    if not text or text.lower() in {"nan", "none", "<na>"}:
        return [], []

    # Trailing "_Frisk" / "_Svak-Klar" are human labels, not trinn.
    values = text.split("_", 1)[0].strip()

    found: dict[str, tuple[str, int]] = {}
    dropped: list[str] = []
    for char in values:
        if char in domain:
            found[char] = domain[char]
        elif char not in dropped:
            dropped.append(char)

    ordered = sorted(found.values(), key=lambda item: item[1])
    return [code for code, _ in ordered], dropped


def encode(recorded: dict[str, object]) -> tuple[str | None, dict[str, list[str]]]:
    """Encode one row's recorded variabel values into a single column value.

    Args:
        recorded: variabel code -> raw recorded value, e.g.
            ``{"LM-UF": "ab", "LM-KI": "0a"}``.

    Returns:
        ``(encoded, dropped)`` — encoded joins each variabel's trinn codes
        with ``|`` (scale order) and the variabler with ``;`` (alphabetical),
        or None when nothing valid was recorded. dropped maps variabel ->
        characters not in its domain.
    """
    groups: list[str] = []
    dropped: dict[str, list[str]] = {}

    for variabel in sorted(recorded):
        trinn, bad = parse_value(recorded[variabel], variabel)
        if trinn:
            groups.append(TRINN_SEPARATOR.join(trinn))
        if bad:
            dropped[variabel] = bad

    return (VARIABEL_SEPARATOR.join(groups) if groups else None), dropped


def decode(encoded: object) -> dict[str, list[str]]:
    """Reverse of :func:`encode`: variabel code -> its trinn codes."""
    if encoded is None or not str(encoded).strip():
        return {}
    out: dict[str, list[str]] = {}
    for group in str(encoded).split(VARIABEL_SEPARATOR):
        for code in group.split(TRINN_SEPARATOR):
            if code := code.strip():
                out.setdefault(code.rsplit("_", 1)[0], []).append(code)
    return out


def _nin3_codes_for_basistrinn(basistrinn: list[str]) -> list[str] | None:
    """NiN 2.3 basistrinn -> ordered NiN 3.0 trinn codes of ONE variabel.

    A hovedtype-adapted trinn spanning several basistrinn ("T4-VM_1" ->
    VM-0, VM-a) and a one-to-many conversion (VM-b -> LM-VM_b, LM-VM_c)
    both widen the candidate set (joined with ``|`` downstream). Returns None
    when any basistrinn lacks a 3.0 conversion or the results mix variables:
    a partial candidate set would narrow the recorded range.
    """
    conversion = load_nin23_variabel_conversion()["basistrinn_to_nin3"]
    domains = _trinn_domains()

    codes: set[str] = set()
    for trinn in basistrinn:
        nin3 = conversion.get(trinn)
        if not nin3:
            return None
        codes.update(nin3)

    variabler = {code.rsplit("_", 1)[0] for code in codes}
    if len(variabler) != 1:
        return None
    variabel = variabler.pop()
    domain = domains.get(variabel)
    if domain is None or any(code.rsplit("_", 1)[1] not in domain for code in codes):
        return None
    return sorted(codes, key=lambda code: domain[code.rsplit("_", 1)[1]][1])


def convert_nin23_recording(raw: object, source_format: str) -> tuple[str | None, list[str]]:
    """Convert one NiN 2.3 variabel recording into a `nin3_variabeltrinn` value.

    Args:
        raw: The packed source value, comma-separated:
            - ``hovedtype_trinn``: ``"T4-VM_1,T4-SS_3"`` (natur_i_vern ULKM) —
              numeric trinn decoded through the per-hovedtype tables.
            - ``lkm_basistrinn``: ``"LKMKI_a,7FA_0,PRRL-VU_0"`` (md_naturtyper
              ninBeskrivelsesvariable) — only ``LKM*`` items are variabel
              recordings; everything else is ignored, not reported.
        source_format: One of ``NIN23_FORMATS``.

    Returns:
        ``(encoded, unconverted)`` — encoded in the standard
        ``LM-VM_0|LM-VM_a;LM-KI_a`` form (or None if nothing converted),
        unconverted listing the recording tokens that could not be carried
        into NiN 3.0 (unknown code, no 3.0 equivalent, or ambiguous target).
    """
    if source_format not in NIN23_FORMATS:
        raise ValueError(f"Unknown NiN 2.3 recording format {source_format!r} (supported: {', '.join(NIN23_FORMATS)})")
    if raw is None:
        return None, []
    text = str(raw).strip()
    if not text or text.lower() in {"nan", "none", "<na>"}:
        return None, []

    hovedtype_trinn = load_nin23_variabel_conversion()["hovedtype_trinn"]

    by_variabel: dict[str, set[str]] = {}
    unconverted: list[str] = []
    for token in text.split(","):
        token = token.strip()
        if not token:
            continue

        if source_format == "hovedtype_trinn":
            if not _HOVEDTYPE_TRINN_PATTERN.match(token):
                unconverted.append(token)
                continue
            basistrinn = hovedtype_trinn.get(token)
            if basistrinn is None:
                unconverted.append(token)
                continue
        else:
            match = _LKM_BASISTRINN_PATTERN.match(token)
            if not match:
                continue  # not an LKM recording (beskrivelsesvariabel etc.)
            basistrinn = [f"{match.group(1)}-{match.group(2)}"]

        codes = _nin3_codes_for_basistrinn(basistrinn)
        if codes is None:
            unconverted.append(token)
            continue
        variabel = codes[0].rsplit("_", 1)[0]
        by_variabel.setdefault(variabel, set()).update(codes)

    if not by_variabel:
        return None, unconverted

    domains = _trinn_domains()
    groups = []
    for variabel in sorted(by_variabel):
        domain = domains[variabel]
        ordered = sorted(by_variabel[variabel], key=lambda code: domain[code.rsplit("_", 1)[1]][1])
        groups.append(TRINN_SEPARATOR.join(ordered))
    return VARIABEL_SEPARATOR.join(groups), unconverted
