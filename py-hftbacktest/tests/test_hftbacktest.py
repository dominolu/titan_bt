import unittest
import numpy as np

from numba import njit

from hftbacktest.types import (
    DEPTH_EVENT, BUY_EVENT, SELL_EVENT, EXCH_EVENT, LOCAL_EVENT, event_dtype,
)

from hftbacktest import (
    BacktestAsset,
    HashMapMarketDepthBacktest,
    ALL_ASSETS, ROIVectorMarketDepthBacktest
)


@njit
def test_run(hbt):
    order_id = 0
    steps = 0
    while hbt.elapse(10_000_000_000) == 0:
        depth = hbt.depth(0)
        best_bid = depth.best_bid
        best_ask = depth.best_ask

        # trades = hbt.last_trades(0)
        #
        # i = 0
        # for trade in trades:
        #     print(trade.local_ts, trade.px, trade.qty)
        #     i += 1
        #     if i > 5:
        #         break

        hbt.clear_last_trades(ALL_ASSETS)

        cnt = 0
        orders = hbt.orders(0)
        values = orders.values()
        while True:
            order = values.next()
            if order is None:
                break
            cnt += 1

        hbt.clear_inactive_orders(ALL_ASSETS)

        if cnt <= 2:
            hbt.submit_buy_order(0, order_id, best_bid, 1, 1, 0, False)
            order_id += 1
            hbt.submit_sell_order(0, order_id, best_ask, 1, 1, 0, False)
            order_id += 1

        assert abs(best_bid - 0.1) < 1e-12
        assert abs(best_ask - 0.100001) < 1e-12
        steps += 1
    return steps


class TestPyHftBacktest(unittest.TestCase):
    def setUp(self) -> None:
        pass

    def test_run_backtest(self):
        arr = np.zeros(10, dtype=event_dtype)
        for i, row in enumerate(arr):
            buy = i % 2 == 0
            timestamp = (i // 2) * 10_000_000_000 + 1_000 + i % 2
            row["ev"] = DEPTH_EVENT | (BUY_EVENT if buy else SELL_EVENT) | LOCAL_EVENT | EXCH_EVENT
            row["exch_ts"] = timestamp
            row["local_ts"] = timestamp
            row["px"] = 0.1 if buy else 0.100001
            row["qty"] = 3

        asset = (
            BacktestAsset()
                .linear_asset(1.0)
                .data(arr)
                .no_partial_fill_exchange()
                .constant_order_latency(100, 100)
                .power_prob_queue_model3(3.0)
                .tick_size(0.000001)
                .lot_size(1.0)
                .last_trades_capacity(1000)
                .roi_lb(0.0)
                .roi_ub(1.0)
        )

        # hbt = HashMapMarketDepthMultiAssetMultiExchangeBacktest([asset])
        hbt = ROIVectorMarketDepthBacktest([asset])
        try:
            self.assertEqual(test_run(hbt), 4)
        finally:
            hbt.close()
