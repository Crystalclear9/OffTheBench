"""Registry used by the command line and experiment drivers."""

from .folktables.catalog import CASES as folktables
from .panels.catalog import CASES as panels

from .external import load_packs

BUILTINS = {**folktables, **panels}
CASES = load_packs(BUILTINS)

CORE_CASES = (
    "A01", "A08", "A13-V1", "A13-V2", "A13-V3", "A13-V4",
    "B02", "B05", "B13-V1", "B13-V2", "B13-V3", "B13-V4",
    "C03", "C05", "C13-V1", "C13-V2", "C13-V3", "C13-V4",
)


def select_cases(requested, difficulty=None):
    """Expand named sets in catalogue order, preserving explicit repetitions."""
    if any(c in ("all", "core", "A", "B", "C") for c in requested):
        if len(requested) != 1:
            raise ValueError("Use one topic, core or all, or repeat --case with individual instances")
        name = requested[0]
        requested = CORE_CASES if name == "core" else [
            k for k in CASES if name == "all" or (k in BUILTINS and k.startswith(name))
        ]
    cases = [k for k in requested if not difficulty or CASES[k].difficulty == difficulty]
    if not cases:
        raise ValueError("No instances match the selected cases and difficulty")
    return cases
