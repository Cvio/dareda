"""Tests that the real pretrained weights are intact and load completely."""

import gzip
import hashlib
from typing import Any

import pytest
import torch
from beatrice_ref.model_files import MODEL_SHA256
from beatrice_ref.model_files import PRETRAINED_FOLDER as PRETRAINED

pytestmark = pytest.mark.skipif(
    not PRETRAINED.is_dir(),
    reason="models/pretrained/ is missing. Run: uv run python tools/fetch_models.py",
)

@pytest.mark.parametrize("name", MODEL_SHA256)
def test_pretrained_files_match_published_sha256(name: str) -> None:
    with open(PRETRAINED / name, "rb") as file:
        actual = hashlib.file_digest(file, "sha256").hexdigest()
    assert actual == MODEL_SHA256[name]


@pytest.mark.slow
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
