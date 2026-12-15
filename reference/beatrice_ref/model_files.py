"""The three pretrained model files: their names, hashes, and folder.

This module does not import PyTorch, so tools/fetch_models.py starts fast.
"""

from pathlib import Path

PRETRAINED_FOLDER = Path(__file__).resolve().parents[2] / "models" / "pretrained"

PHONE_EXTRACTOR_FILE = "122_checkpoint_03000000.pt"
PITCH_ESTIMATOR_FILE = "104_3_checkpoint_00300000.pt"
BASE_CHECKPOINT_FILE = "151_checkpoint_libritts_r_200_02750000.pt.gz"

# SHA-256 values that Hugging Face lists for the pinned trainer commit.
MODEL_SHA256 = {
    PHONE_EXTRACTOR_FILE: (
        "46e2d609825ace2158c83672cfc9cc1dcb3c2b7c8d294ee911fcb6840a592bae"
    ),
    PITCH_ESTIMATOR_FILE: (
        "174e5411009e0e4f6ee8a8c97c4cd2f646791eae1b9aa2b425acb797e0353ef4"
    ),
    BASE_CHECKPOINT_FILE: (
        "14ecdb01e51cf22b80664973daa3dedeeb0bada48bbf5262e58950c818cdcb1a"
    ),
}
