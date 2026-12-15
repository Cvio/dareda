"""Tests that dareda reads the model files the trainer writes (Phase 3, D59, D60)."""

import copy
import io
import math
from pathlib import Path
from typing import Any, NamedTuple
from unittest import mock

import numpy as np
import pytest
import torch
from torch_ref.files import read_clip
from torch_ref.from_folder import (
    phone_extractor_from_arrays,
    pitch_estimator_from_arrays,
)
from torch_ref.model_files import (
    PHONE_EXTRACTOR_FILE,
    PITCH_ESTIMATOR_FILE,
    PRETRAINED_FOLDER,
)
from torch_ref.upstream import load_trainer
from dareda.model_folder import read_phone_extractor, read_pitch_estimator
from matching import CLIPS, CLIPS_FOLDER

pytestmark = pytest.mark.skipif(
    not PRETRAINED_FOLDER.is_dir(),
    reason="models/pretrained/ is missing. Run: uv run python tools/fetch_models.py",
)


class Export(NamedTuple):
    path: Path
    written: list[np.ndarray]
    model: Any


def dump_and_record(model: Any, path: Path) -> Export:
    """Write a model file with the trainer's own `dump()`.

    Also return the model, and every array the trainer wrote, in order. They are
    recorded as the trainer's own `dump_params` writes them, so they don't depend on
    our reader.
    """
    trainer: Any = load_trainer()
    written: list[np.ndarray] = []
    write = trainer.dump_params

    def record_and_write(params: torch.Tensor | None, f: Any) -> None:
        if params is not None:
            written.append(params.detach().numpy().copy())
        write(params, f)

    with mock.patch.object(trainer, "dump_params", record_and_write):
        model.dump(path)
    return Export(path, written, model)


def export_phone_extractor(folder: Path) -> Export:
    """Write phone_extractor.bin the way the trainer's export does."""
    model = load_trainer().PhoneExtractor()
    checkpoint = torch.load(PRETRAINED_FOLDER / PHONE_EXTRACTOR_FILE, weights_only=True)
    model.load_state_dict(checkpoint["phone_extractor"])
    # The same steps as the trainer's export, near line 4,436 of its __main__.py.
    model.remove_weight_norm()
    model.merge_weights()
    model.half()
    return dump_and_record(model, folder / "phone_extractor.bin")


def export_pitch_estimator(folder: Path) -> Export:
    """Write pitch_estimator.bin the way the trainer's export does."""
    model = load_trainer().PitchEstimator()
    checkpoint = torch.load(PRETRAINED_FOLDER / PITCH_ESTIMATOR_FILE, weights_only=True)
    model.load_state_dict(checkpoint["pitch_estimator"])
    # The same steps as the trainer's export, near line 4,442 of its __main__.py.
    model.merge_weights()
    model.half()
    return dump_and_record(model, folder / "pitch_estimator.bin")


@pytest.fixture(scope="module")
def exported(tmp_path_factory: pytest.TempPathFactory) -> Export:
    return export_phone_extractor(tmp_path_factory.mktemp("paraphernalia"))


def same_bits(ours: np.ndarray, theirs: np.ndarray) -> bool:
    """Compare the raw 16-bit patterns, not the values."""
    return np.array_equal(ours.view(np.uint16), theirs.view(np.uint16))


def test_phone_extractor_file_reads_back_exactly(exported: Export) -> None:
    path, written, _ = exported
    weights = read_phone_extractor(path)

    assert len(written) > 100  # The recorder saw the whole model.
    assert [w.shape for w in weights.values()] == [a.shape for a in written]
    for (name, ours), theirs in zip(weights.items(), written, strict=True):
        assert ours.dtype == theirs.dtype == np.float16, name
        assert same_bits(ours, theirs), name
    assert sum(w.nbytes for w in weights.values()) == path.stat().st_size


def test_every_array_has_its_trainer_name(exported: Export) -> None:
    weights = read_phone_extractor(exported.path)
    state = exported.model.state_dict()
    # The trainer rearranges these per head before it writes them, so they have no
    # parameter of the same shape. The test above checks their place in the file.
    rearranged = {name for name in weights if ".mha.in_proj_" in name}
    assert len(rearranged) == 2 * 20
    for name, ours in weights.items():
        if name not in rearranged:
            assert same_bits(ours, state[name].numpy()), name


def trainer_rounded_attention_input(mha: Any) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the attention input weight and bias as the trainer's dump rounds them.

    The trainer's own `dump_layer` does the work: it scales the query and key, and
    rounds them to float16 again. We record the arrays it writes, and take the
    tensors they are views of. Those still have PyTorch's layout, so none of our
    own unpacking is used here.
    """
    trainer: Any = load_trainer()
    written: list[torch.Tensor] = []

    def record(params: torch.Tensor | None, f: Any) -> None:
        if params is not None:
            written.append(params)

    with mock.patch.object(trainer, "dump_params", record):
        trainer.dump_layer(mha, io.BytesIO())
    weight, bias = written[0]._base, written[1]._base
    assert weight is not None and weight.shape == mha.in_proj_weight.shape
    assert bias is not None and bias.shape == mha.in_proj_bias.shape
    return weight, bias


def golden_phone_extractor(exported: Export) -> Any:
    """The trainer's phone extractor, exactly as its export rounds it (D59).

    Merged and rounded to float16, with the query and key rounded a second time by
    the trainer's dump. Built from the trainer's model, never from the file. It runs
    in float32.
    """
    model = copy.deepcopy(exported.model)
    rounded = [trainer_rounded_attention_input(b.mha) for b in model.backbone.convnext]
    model.float()
    for block, (weight, bias) in zip(model.backbone.convnext, rounded, strict=True):
        mha = block.mha
        # PyTorch's attention scales by 1 / sqrt(head_channels) itself, so the
        # trainer's scale is taken back out.
        root = math.sqrt(math.sqrt(mha.embed_dim // mha.num_heads))
        query_and_key = 2 * mha.embed_dim
        pairs = ((mha.in_proj_weight, weight), (mha.in_proj_bias, bias))
        for parameter, value in pairs:
            parameter.data = value.float()
            parameter.data[:query_and_key] *= root
    return model.eval()


def phones(model: Any, clip: str) -> torch.Tensor:
    audio = torch.from_numpy(read_clip(CLIPS_FOLDER / f"{clip}.wav"))
    audio = audio[: len(audio) // 160 * 160]
    with torch.no_grad():
        return model(audio[None, None], return_stats=False)


def test_loaded_phone_extractor_gives_the_trainers_output_exactly(
    exported: Export,
) -> None:
    # This checks what each array means, not only where it is in the file.
    # It is exact, not within D26's float32 limit: both run the same float32 math on
    # the same float16 weights (D59).
    ours = phone_extractor_from_arrays(read_phone_extractor(exported.path))
    golden = golden_phone_extractor(exported)
    for clip in CLIPS:
        expected = phones(golden, clip)
        assert expected.abs().max() > 0, "comparing silence proves nothing"
        assert torch.equal(phones(ours, clip), expected), clip


@pytest.mark.parametrize("change", ["two bytes more", "two bytes fewer"])
def test_a_file_of_the_wrong_size_is_refused(
    exported: Export, tmp_path: Path, change: str
) -> None:
    content = exported.path.read_bytes()
    wrong = tmp_path / "phone_extractor.bin"
    wrong.write_bytes(content + b"\0\0" if change == "two bytes more" else content[:-2])
    with pytest.raises(ValueError, match="phone_extractor.bin"):
        read_phone_extractor(wrong)


@pytest.fixture(scope="module")
def exported_pitch(tmp_path_factory: pytest.TempPathFactory) -> Export:
    return export_pitch_estimator(tmp_path_factory.mktemp("paraphernalia"))


def test_pitch_estimator_file_reads_back_exactly(exported_pitch: Export) -> None:
    path, written, _ = exported_pitch
    weights = read_pitch_estimator(path)

    assert len(written) > 50  # The recorder saw the whole model.
    assert [w.shape for w in weights.values()] == [a.shape for a in written]
    for (name, ours), theirs in zip(weights.items(), written, strict=True):
        assert ours.dtype == theirs.dtype == np.float16, name
        assert same_bits(ours, theirs), name
    assert sum(w.nbytes for w in weights.values()) == path.stat().st_size


def test_every_pitch_array_has_its_trainer_name(exported_pitch: Export) -> None:
    # No array is rearranged here: the pitch estimator has no attention.
    state = exported_pitch.model.state_dict()
    for name, ours in read_pitch_estimator(exported_pitch.path).items():
        assert same_bits(ours, state[name].numpy()), name


def pitch_logits(model: Any, clip: str) -> torch.Tensor:
    audio = torch.from_numpy(read_clip(CLIPS_FOLDER / f"{clip}.wav"))
    audio = audio[: len(audio) // 160 * 160]
    with torch.no_grad():
        logits, _ = model(audio[None, None])
    return logits


def test_loaded_pitch_estimator_gives_the_trainers_output_exactly(
    exported_pitch: Export,
) -> None:
    # The raw logits, before a bin is picked: a small error could flip the winner.
    # The golden is the plain float16 model (D59). Without attention, the trainer's
    # dump rounds nothing a second time, so the match should be exact.
    ours = pitch_estimator_from_arrays(read_pitch_estimator(exported_pitch.path))
    golden = copy.deepcopy(exported_pitch.model).float().eval()
    for clip in CLIPS:
        expected = pitch_logits(golden, clip)
        assert expected.abs().max() > 0, "comparing silence proves nothing"
        assert torch.equal(pitch_logits(ours, clip), expected), clip


@pytest.mark.parametrize("change", ["two bytes more", "two bytes fewer"])
def test_a_pitch_file_of_the_wrong_size_is_refused(
    exported_pitch: Export, tmp_path: Path, change: str
) -> None:
    content = exported_pitch.path.read_bytes()
    wrong = tmp_path / "pitch_estimator.bin"
    wrong.write_bytes(content + b"\0\0" if change == "two bytes more" else content[:-2])
    with pytest.raises(ValueError, match="pitch_estimator.bin"):
        read_pitch_estimator(wrong)
