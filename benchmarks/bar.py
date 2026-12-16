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
    parser.add_argument("--assets", type=int, default=100)
    parser.add_argument("--frames", type=int, default=10000)
    parser.add_argument("--stride", type=int, default=24, help="frames between rebalances, 0 for no trading")
    parser.add_argument("--instances", type=int, default=1)
    args = parser.parse_args()
    if min(args.frames, args.assets, args.instances) < 1 or args.stride < 0:
        parser.error("frames, assets and instances must be positive, and stride nonnegative")

    timestamps = np.arange(1, args.frames + 1, dtype=np.int64) * 300_000_000_000
    price = np.broadcast_to(100 + (np.arange(args.frames) % 20)[:, None], (args.frames, args.assets))
    price = np.ascontiguousarray(price, dtype=np.float64)
    volume = np.ones_like(price)
    assets = [BarAsset(i) for i in range(args.assets)]
    started = perf_counter()
    with BarData(timestamps, timestamps - 300_000_000_000, price, price, price, price, volume, assets) as data:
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
            print(f"{label} {duration:.3f}s  {frames * args.assets / duration:,.0f} asset-bars/s  {rss_mib:,.1f} MiB peak RSS")


if __name__ == "__main__":
    main()
