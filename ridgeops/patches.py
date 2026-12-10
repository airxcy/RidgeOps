"""Extract the legacy tracker's grayscale appearance patches from one device frame."""

import operator

import torch


def extract_bgr_patches(
    frame: torch.Tensor, origins_xy: torch.Tensor, size_hw: tuple[int, int] = (128, 64)
) -> torch.Tensor:
    """Crop at integer top-left (x,y) positions, replicate borders, and return [B,H,W]."""
    if frame.ndim != 3 or frame.shape[-1] != 3 or frame.dtype != torch.uint8:
        raise ValueError("frame must be a uint8 BGR tensor with shape [height,width,3]")
    height, width, _ = frame.shape
    if not height or not width:
        raise ValueError("frame must have a positive height and width")
    if origins_xy.ndim != 2 or origins_xy.shape[1] != 2:
        raise ValueError("origins_xy must have shape [batch,2]")
    if origins_xy.device != frame.device or origins_xy.dtype not in (torch.int32, torch.int64):
        raise ValueError("origins_xy must contain integer coordinates on the frame device")
    patch_h, patch_w = map(operator.index, size_hw)
    if patch_h < 1 or patch_w < 1:
        raise ValueError("patch dimensions must be positive")
    # Bounding the start also avoids overflow when an off-frame origin is near INT64_MAX.
    x0 = origins_xy[:, 0].to(torch.int64).clamp(-patch_w, width)
    y0 = origins_xy[:, 1].to(torch.int64).clamp(-patch_h, height)
    x = (x0[:, None] + torch.arange(patch_w, device=frame.device)).clamp(0, width - 1)
    y = (y0[:, None] + torch.arange(patch_h, device=frame.device)).clamp(0, height - 1)
    indices = y[:, :, None] * width + x[:, None, :]
    bgr = frame.reshape(-1, 3).index_select(0, indices.flatten())
    bgr = bgr.reshape(origins_xy.shape[0], patch_h, patch_w, 3).float()
    return (0.1140 * bgr[..., 0] + 0.5870 * bgr[..., 1] + 0.2989 * bgr[..., 2]) / 255
