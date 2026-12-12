"""Tests that the real pretrained weights are intact and load completely."""

import gzip
import hashlib
from pathlib import Path
from typing import Any

import pytest
import torch
from beatrice_ref.converter import load_converter

PRETRAINED = Path(__file__).resolve().parent.parent / "models" / "pretrained"

pytestmark = pytest.mark.skipif(
    not PRETRAINED.is_dir(),
    reason="models/pretrained/ is missing. CLAUDE.md says how to download it.",
)

# SHA-256 values that Hugging Face lists for the pinned commit.
PUBLISHED_SHA256 = {
    "122_checkpoint_03000000.pt": (
        "46e2d609825ace2158c83672cfc9cc1dcb3c2b7c8d294ee911fcb6840a592bae"
    ),
    "104_3_checkpoint_00300000.pt": (
        "174e5411009e0e4f6ee8a8c97c4cd2f646791eae1b9aa2b425acb797e0353ef4"
    ),
    "151_checkpoint_libritts_r_200_02750000.pt.gz": (
        "14ecdb01e51cf22b80664973daa3dedeeb0bada48bbf5262e58950c818cdcb1a"
    ),
}


@pytest.mark.parametrize("name", PUBLISHED_SHA256)
def test_pretrained_files_match_published_sha256(name: str) -> None:
    with open(PRETRAINED / name, "rb") as file:
        actual = hashlib.file_digest(file, "sha256").hexdigest()
    assert actual == PUBLISHED_SHA256[name]


@pytest.fixture(scope="module")
def converter() -> Any:
    return load_converter(PRETRAINED)


def test_converter_loads_every_pretrained_weight(converter: Any) -> None:
    phone = torch.load(PRETRAINED / "122_checkpoint_03000000.pt", weights_only=True)
    pitch = torch.load(PRETRAINED / "104_3_checkpoint_00300000.pt", weights_only=True)
    with gzip.open(PRETRAINED / "151_checkpoint_libritts_r_200_02750000.pt.gz") as file:
        base = torch.load(file, weights_only=True)

    for model, expected in [
        (converter.frozen_modules["phone_extractor"], phone["phone_extractor"]),
        (converter.frozen_modules["pitch_estimator"], pitch["pitch_estimator"]),
        (converter, base["net_g"]),
    ]:
        actual = model.state_dict()
        assert actual.keys() == expected.keys()
        assert all(torch.equal(actual[key], expected[key]) for key in expected)


def test_converter_uses_the_target_speakers_codebook(converter: Any) -> None:
    audio = torch.randn(1, 1, 16000, generator=torch.Generator().manual_seed(0))
    phone_extractor = converter.frozen_modules["phone_extractor"]

    phones = []
    for speaker in (0, 1):
        converter.vq.set_target_speaker_ids(torch.tensor([speaker]))
        phones.append(phone_extractor.units(audio))

    assert not torch.equal(phones[0], phones[1])


@torch.inference_mode()
def test_vocoder_prenet_repeats_its_output(converter: Any) -> None:
    random = torch.Generator().manual_seed(0)
    features = torch.randn(1, 256, 100, generator=random)
    speaker_embedding = torch.randn(1, 384, 128, generator=random)

    first = converter.vocoder.prenet(features, speaker_embedding)
    second = converter.vocoder.prenet(features, speaker_embedding)

    assert torch.equal(first, second)
