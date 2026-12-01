"""CUDA and checkpoint helpers for the DiCo-CLIP entry points."""
from datetime import timedelta
import os
from pathlib import Path
import torch
import torch.distributed as dist


def require_single_cuda_device():
    if not torch.cuda.is_available():
        raise RuntimeError("DiCo-CLIP training/testing requires a CUDA-enabled PyTorch installation.")
    if torch.cuda.device_count() != 1:
        raise RuntimeError("Select one GPU, for example: CUDA_VISIBLE_DEVICES=0 python train.py ...")


def initialize_training_devices(args):
    """Select each worker's GPU before the model or cached CLIP features exist."""
    args.world_size = int(os.environ.get("WORLD_SIZE", "1"))
    args.rank = int(os.environ.get("RANK", "0"))
    args.local_rank = int(os.environ.get("LOCAL_RANK", args.local_rank))
    args.distributed = args.world_size > 1
    if not args.distributed:
        require_single_cuda_device()
        args.rank = args.local_rank = 0
        return
    if not torch.cuda.is_available() or args.local_rank >= torch.cuda.device_count():
        raise RuntimeError("Each training worker requires its own visible CUDA GPU.")
    torch.cuda.set_device(args.local_rank)
    # Other workers wait here while rank 0 performs the existing validation run.
    dist.init_process_group(backend="nccl", timeout=timedelta(hours=6))


def synchronize_model(model):
    """Start all training workers from the same parameters and buffers."""
    if not dist.is_initialized():
        return
    with torch.no_grad():
        for tensor in list(model.parameters()) + list(model.buffers()):
            dist.broadcast(tensor, src=0)


def synchronize_optimizer_gradients(optimizer):
    """Average update gradients after the outer segmentation backward pass.

    GradCAM runs its own backward inside forward. Explicit synchronization here
    leaves those attribution gradients outside the training collectives.
    """
    if not dist.is_initialized():
        return
    parameters = []
    seen = set()
    for group in optimizer.param_groups:
        for parameter in group["params"]:
            if parameter.requires_grad and id(parameter) not in seen:
                parameters.append(parameter)
                seen.add(id(parameter))
    if not parameters:
        return
    with torch.no_grad():
        present = torch.tensor([p.grad is not None for p in parameters],
                               dtype=torch.int32, device=parameters[0].device)
        dist.all_reduce(present)
        # A parameter unused by every worker must retain grad=None (AdamW).
        active = present.cpu().tolist()
        for parameter, count in zip(parameters, active):
            if count == 0:
                continue
            gradient = parameter.grad
            if gradient is None:
                gradient = torch.zeros_like(parameter)
            dist.all_reduce(gradient)
            gradient.div_(dist.get_world_size())
            parameter.grad = gradient


def cleanup_distributed():
    if dist.is_initialized():
        dist.destroy_process_group()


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
