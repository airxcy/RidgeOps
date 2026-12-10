"""Select an explicit accelerator. Operators take their device from the input tensors."""

import torch


def resolve_device(name: str | torch.device) -> torch.device:
    """Resolve cpu, cuda[:index] or npu[:index], checking availability."""
    kind = str(name).split(":", 1)[0]
    if kind == "npu":
        try:
            import torch_npu  # noqa: F401 - registers the NPU device
        except ImportError as exc:
            raise RuntimeError("NPU requires a matching torch_npu and CANN installation") from exc
    if kind not in {"cpu", "cuda", "npu"}:
        raise ValueError(f"Unsupported device {name!r}, expected cpu, cuda or npu")
    device = torch.device(name)
    if kind != "cpu":
        backend = getattr(torch, kind)
        if not backend.is_available():
            raise RuntimeError(f"Requested {kind} backend is unavailable")
        if device.index is not None and device.index >= backend.device_count():
            raise ValueError(f"Device {device} is outside the visible {kind} device range")
    return device
