"""Named class systems for the delivered products.

One block per product in ``class_systems.yaml``, keyed by class index. Each
entry carries the NiN ``code`` (merged classes joined with " + "), a Norwegian
``label`` and an RGB(A) ``color``.

An entry marked ``burn_only: true`` is a class no model predicts, which only an
authoritative burn layer supplies (fjell has no farmland, but burns it). Those
entries come after the model's classes and are left out unless asked for, so the
class list still matches the model's bands everywhere but in the postprocessing.
"""

from dataclasses import dataclass
from pathlib import Path

import yaml

_PATH = Path(__file__).parent / "class_systems.yaml"


@dataclass(frozen=True)
class ClassEntry:
    idx: int
    code: str
    label: str
    color: tuple[int, int, int, int]
    burn_only: bool = False

    @property
    def name(self) -> str:
        """Display form, e.g. ``NA-TA01 (nakent berg)``."""
        return f"{self.code} ({self.label})" if self.label else self.code


def available_class_systems() -> list[str]:
    return sorted(yaml.safe_load(_PATH.read_text()))


def load_class_system(name: str | None, burn_only: bool = False) -> list[ClassEntry] | None:
    """Load a named class system as ``ClassEntry`` rows sorted by class index.

    ``burn_only=True`` includes the classes only a burn layer supplies.
    """
    if name is None:
        return None
    data = yaml.safe_load(_PATH.read_text())
    if name not in data:
        raise ValueError(f"Unknown class system '{name}'. Available: {sorted(data)}")
    entries = []
    for k, v in data[name].items():
        color = tuple(v["color"])
        if len(color) == 3:
            color = (*color, 255)
        if v.get("burn_only", False) and not burn_only:
            continue
        entries.append(
            ClassEntry(
                idx=int(k),
                code=v["code"],
                label=v.get("label", ""),
                color=color,
                burn_only=bool(v.get("burn_only", False)),
            )
        )
    entries.sort(key=lambda e: e.idx)
    return entries
