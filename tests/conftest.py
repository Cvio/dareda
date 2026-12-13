"""Shared test setup."""

from typing import Any

import pytest
from beatrice_ref.converter import PRETRAINED_FOLDER, load_converter


@pytest.fixture(scope="session")
def converter() -> Any:
    """The trainer's model with its real weights, loaded once for all tests."""
    if not PRETRAINED_FOLDER.is_dir():
        pytest.skip("models/pretrained/ is missing. CLAUDE.md says how to get it.")
    return load_converter(PRETRAINED_FOLDER)
