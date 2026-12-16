"""Run tiled OHLCV examples with a Numba-owned strategy loop."""

import numpy as np
from numba import njit

from titan_bt import BarAsset, BarBacktest, BarData, EventKind, FundingEvent, performance


@njit(nogil=True)
def targets(bt, weights):
    while True:
        status = bt.next_frame()
        if status != 0:
            return status
        status = bt.rebalance_weight(weights[bt.time_index])
        if status < 0:
            return status


@njit(nogil=True)
def breakout(bt, previous_high):
    while True:
        status = bt.next_frame()
        if status != 0:
            return status
        frame = bt.time_index
        if frame > 0 and frame + 1 < len(previous_high) and bt.position(0) == 0:
            status = bt.submit_order(
                frame, 0, 1.0, 2, previous_high[frame], False,
                bt.timestamp + 86_400_000_000_000,
            )
            if status < 0:
                return status


def main():
    day = 86_400_000_000_000
    timestamps = np.arange(1, 21, dtype=np.int64) * day
    offsets = np.arange(len(timestamps), dtype=np.float64)
    close = np.column_stack((100 + offsets, 100 + 0.6 * offsets + 2 * np.sin(offsets)))
    high = np.ceil(close + 1)
    low = np.floor(close - 1)
    trend = np.zeros_like(close)
    trend[1:, 0] = 0.5 * (close[1:, 0] > close[:-1, 0])

    momentum = np.zeros_like(close)
    trailing = close[3:] / close[:-3] - 1
    momentum[np.arange(3, len(close)), trailing.argmax(axis=1)] = 0.5

    pair = np.zeros_like(close)
    spread = close[:, 0] / close[:, 1] - 1
    pair[1:, 0] = -0.3 * np.sign(spread[1:] - spread[:-1])
    pair[:, 1] = -pair[:, 0]

    # Fixed hedge under an externally supplied periodic funding schedule.
    carry = np.tile(np.array([-0.25, 0.25]), (len(close), 1))
    funding = [
        FundingEvent(timestamps[i] - day // 2, 0, 0.001, close[i, 0])
        for i in range(3, len(close), 3)
    ]
    assets = [BarAsset(i, leverage=2) for i in range(close.shape[1])]
    prices = (timestamps, timestamps - day, close, high, low, close, np.ones_like(close), assets)
    with BarData(*prices) as cash_data, BarData(*prices, funding=funding) as perpetual_data:
        for name, weights, data, account in (
            ("trend", trend, cash_data, "cash"),
            ("cross-sectional momentum", momentum, cash_data, "cash"),
            ("pair", pair, perpetual_data, "linear_perpetual"),
            ("funding carry", carry, perpetual_data, "linear_perpetual"),
        ):
            with BarBacktest(data, 10_000, account=account) as bt:
                assert targets(bt.strategy, weights) == 1
                print(name, round(bt.equity(), 2), performance(bt.snapshots(), periods_per_year=365))
        with BarBacktest(cash_data, 10_000) as bt:
            assert breakout(bt.strategy, high[:, 0]) == 1
            print("breakout fills", np.count_nonzero(bt.events()["kind"] == EventKind.FILLED))


if __name__ == "__main__":
    main()
