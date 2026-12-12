"""Load the untouched trainer code from `reference/upstream/`."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

TRAINER_FILE = (
    Path(__file__).resolve().parent.parent
    / "upstream"
    / "beatrice_trainer"
    / "__main__.py"
)

# Any unused name works, but never "__main__". Python already uses that name for
# the running program, so load_trainer() would return that program instead.
MODULE_NAME = "beatrice_upstream"


def load_trainer() -> ModuleType:
    """Return the trainer as a module. Only the first call runs its code."""
    if MODULE_NAME in sys.modules:
        return sys.modules[MODULE_NAME]

    spec = importlib.util.spec_from_file_location(MODULE_NAME, TRAINER_FILE)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules[MODULE_NAME] = module
    return module
