"""CUDA and checkpoint helpers for the DiCo-CLIP entry points."""
from pathlib import Path
import torch


def require_single_cuda_device():
    if not torch.cuda.is_available():
        raise RuntimeError("DiCo-CLIP training/testing requires a CUDA-enabled PyTorch installation.")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Select one GPU, for example: CUDA_VISIBLE_DEVICES=0 python train.py ...")


def load_model_checkpoint(model, path):
    path = Path(path).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"DiCo-CLIP checkpoint not found: {path}")
    checkpoint = torch.load(str(path), map_location="cpu")
    state_dict = checkpoint.get("state_dict", checkpoint)
    cleaned = {}
    for name, value in state_dict.items():
        name = name[7:] if name.startswith("module.") else name
        # Resized positional embeddings are created for each image resolution.
        if not name.endswith("positional_embedding_new"):
            cleaned[name] = value
    model.load_state_dict(cleaned, strict=True)
    return checkpoint
