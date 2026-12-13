"""Build the trainer's converter model with its real pretrained weights."""

import gzip
from pathlib import Path
from typing import Any

import torch

from beatrice_ref.upstream import load_trainer

PRETRAINED_FOLDER = Path(__file__).resolve().parents[2] / "models" / "pretrained"

PHONE_EXTRACTOR_FILE = "122_checkpoint_03000000.pt"
PITCH_ESTIMATOR_FILE = "104_3_checkpoint_00300000.pt"
BASE_CHECKPOINT_FILE = "151_checkpoint_libritts_r_200_02750000.pt.gz"


def load_converter(pretrained_folder: Path) -> Any:
    """Return the trainer's `ConverterNetwork`, ready to convert audio on the CPU.

    Loading is strict: a missing or leftover weight raises an error. The trainer
    only prints a warning for some of these files.
    """
    trainer = load_trainer()

    phone_extractor = trainer.PhoneExtractor()
    weights = _load_weights(pretrained_folder / PHONE_EXTRACTOR_FILE)
    phone_extractor.load_state_dict(weights["phone_extractor"])

    pitch_estimator = trainer.PitchEstimator()
    weights = _load_weights(pretrained_folder / PITCH_ESTIMATOR_FILE)
    pitch_estimator.load_state_dict(weights["pitch_estimator"])

    weights = _load_weights(pretrained_folder / BASE_CHECKPOINT_FILE)["net_g"]
    settings = trainer.dict_default_hparams
    converter = trainer.ConverterNetwork(
        phone_extractor,
        pitch_estimator,
        n_speakers=len(weights["embed_speaker.weight"]),
        pitch_bins=settings["pitch_bins"],
        hidden_channels=settings["hidden_channels"],
        vq_topk=settings["vq_topk"],
    )
    converter.load_state_dict(weights)
    # Without this, the model runs but skips the target speaker's codebook.
    converter.enable_hook()
    # The trainer's CrossAttention applies dropout even in eval mode (decision D10).
    for module in converter.modules():
        if isinstance(module, trainer.CrossAttention):
            module.dropout = 0.0
    return converter.eval()


def _load_weights(file: Path) -> dict[str, Any]:
    """Read a checkpoint. `weights_only` stops the file from running code."""
    if file.suffix == ".gz":
        with gzip.open(file) as stream:
            return torch.load(stream, map_location="cpu", weights_only=True)
    return torch.load(file, map_location="cpu", weights_only=True)
