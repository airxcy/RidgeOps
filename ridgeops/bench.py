"""Compare full-window refits and rolling updates on the same synthetic panel."""

import argparse
import json
import statistics
import time

import torch

from .device import resolve_device
from .ridge import ridge_fit, rolling_ridge


def synchronize(device):
    if device.type != "cpu":
        getattr(torch, device.type).synchronize(device)


def measure(call, device, repeats):
    call()
    synchronize(device)
    samples = []
    for _ in range(repeats):
        start = time.perf_counter()
        result = call()
        synchronize(device)
        samples.append((time.perf_counter() - start) * 1000)
    return statistics.median(samples), result


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--days", type=int, default=272)
    parser.add_argument("--window", type=int, default=252)
    parser.add_argument("--factors", type=int, default=20)
    parser.add_argument("--assets", type=int, default=3000)
    parser.add_argument("--alpha", type=float, default=1.0)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--cpu-threads", type=int, default=4)
    args = parser.parse_args()
    if min(args.window, args.assets, args.factors, args.repeats, args.cpu_threads) < 1 or args.days < args.window:
        parser.error("positive dimensions and days >= window are required")
    device = resolve_device(args.device)
    torch.set_num_threads(args.cpu_threads)
    rng = torch.Generator().manual_seed(41)
    host_x = torch.randn(args.days, args.factors, generator=rng)
    host_y = torch.randn(args.days, args.assets, generator=rng)
    x, y = host_x.to(device), host_y.to(device)
    synchronize(device)

    def refit():
        fits = [ridge_fit(x[i:i + args.window], y[i:i + args.window], alpha=args.alpha)
                for i in range(args.days - args.window + 1)]
        return tuple(torch.stack(group) for group in zip(*fits))

    refit_ms, full = measure(refit, device, args.repeats)
    rolling_ms, rolling = measure(lambda: rolling_ridge(x, y, args.window, alpha=args.alpha),
                                  device, args.repeats)
    # Inspect the result only after both device-resident timings.
    errors = [(a - b).abs().amax().item() for a, b in zip(full, rolling)]
    print(json.dumps({
        **vars(args), "torch": str(torch.__version__), "dtype": "float32",
        "windows": args.days - args.window + 1,
        "timed": "warm device-resident fit and outputs, synchronized, median milliseconds",
        "refit_ms": refit_ms, "rolling_ms": rolling_ms,
        "max_coefficient_difference": errors[0], "max_intercept_difference": errors[1],
    }, indent=2))


if __name__ == "__main__":
    main()
