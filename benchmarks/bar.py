"""Measure Bar throughput, peak RSS and cold/hot Numba execution."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import resource
import sys
from time import perf_counter

import numpy as np
from numba import njit
from titan_bt import BarAsset, BarBacktest, BarData


@njit(nogil=True)
def advance(bt, stride):
    weights = np.full(bt.num_assets, 0.75 / bt.num_assets)
    while True:
        status = bt.next_frame()
        if status != 0:
            return status
        if stride and bt.time_index % stride == 0:
            status = bt.rebalance_weight(weights)
            if status < 0:
                return status


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scenario", choices=("smoke", "minute-year", "five-minute-three-years", "daily-decade"), default="smoke")
    parser.add_argument("--assets", type=int)
    parser.add_argument("--frames", type=int)
    parser.add_argument("--stride", type=int, default=24, help="frames between rebalances, 0 for no trading")
    parser.add_argument("--instances", type=int, default=1)
    args = parser.parse_args()
    defaults = {
        "smoke": (100, 10_000, 5),
        "minute-year": (1, 365 * 24 * 60, 1),
        "five-minute-three-years": (100, 3 * 365 * 24 * 12, 5),
        "daily-decade": (5_000, 2_520, 24 * 60),
    }
    default_assets, default_frames, minutes = defaults[args.scenario]
    assets_count = default_assets if args.assets is None else args.assets
    frames_count = default_frames if args.frames is None else args.frames
    if min(frames_count, assets_count, args.instances) < 1 or args.stride < 0:
        parser.error("frames, assets and instances must be positive, and stride nonnegative")

    interval = minutes * 60_000_000_000
    if args.scenario == "daily-decade":
        dates = np.busday_offset("2000-01-03", np.arange(frames_count))
        timestamps = dates.astype("datetime64[ns]").astype(np.int64) + 16 * 60 * 60_000_000_000
        opening = timestamps - 390 * 60_000_000_000
    else:
        timestamps = np.arange(1, frames_count + 1, dtype=np.int64) * interval
        opening = timestamps - interval

    # A synthetic panel with one shared immutable price column and shared masks.
    # This preserves the full frame/asset traversal without five copies of the
    # same synthetic values. RSS therefore measures this fixture's layout.
    series = b"".join(np.float64(100 + i).tobytes() * assets_count for i in range(20))
    full_cycles, remainder = divmod(frames_count, 20)
    prices = series * full_cycles if remainder == 0 else (
        (series * (full_cycles + 1))[:frames_count * assets_count * 8]
    )
    shape = (frames_count, assets_count)
    price = np.frombuffer(prices, dtype=np.float64).reshape(shape)
    valid = np.frombuffer(b"\x01" * (frames_count * assets_count), dtype=np.uint8).reshape(shape)
    assets = [BarAsset(i) for i in range(assets_count)]
    started = perf_counter()
    with BarData(timestamps, opening, price, price, price, price, price, assets, valid=valid) as data:
        print(f"data initialization {perf_counter() - started:.3f}s")
        for label in ("cold", "hot"):
            def run():
                with BarBacktest(data, 1_000_000, records="minimal") as bt:
                    status = advance(bt.strategy, args.stride)
                    if status != 1:
                        raise RuntimeError(f"unexpected engine status {status}")
                    return len(bt.snapshots())

            started = perf_counter()
            if args.instances == 1:
                frames = run()
            else:
                with ThreadPoolExecutor(max_workers=args.instances) as pool:
                    frames = sum(pool.map(lambda _: run(), range(args.instances)))
            duration = perf_counter() - started
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            rss_mib = rss / (1024 ** 2 if sys.platform == "darwin" else 1024)
            print(f"{label} {duration:.3f}s  {frames * assets_count / duration:,.0f} asset-bars/s  {rss_mib:,.1f} MiB peak RSS")


if __name__ == "__main__":
    main()
