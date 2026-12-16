import unittest
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numba import njit

from titan_bt import BarAsset, BarBacktest, BarData, EventKind, FundingEvent, SettlementEvent


def bars(close, *, assets=None, open_=None, high=None, low=None, open_times=None, **options):
    close = np.array(close, dtype=float)
    timestamps = np.arange(1, len(close) + 1, dtype="i8") * 10
    return BarData(
        timestamps, timestamps - 10 if open_times is None else open_times,
        close if open_ is None else open_, close if high is None else high,
        close if low is None else low, close, np.ones_like(close),
        [BarAsset(i) for i in range(close.shape[1])] if assets is None else assets,
        **options,
    )


@njit(nogil=True)
def enter_once(bt, target):
    if bt.next_frame() != 0:
        return -10
    if bt.timestamp != 10 or bt.time_index != 0:
        return -11
    status = bt.rebalance_qty(target)
    if status != 0:
        return status
    while True:
        status = bt.next_frame()
        if status != 0:
            return status


class BarTest(unittest.TestCase):
    def test_market_waits_and_eof_cancels(self):
        with bars([[100], [np.nan], [103]], valid=[[1], [0], [1]]) as data:
            with BarBacktest(data, 1000, records="full") as bt:
                self.assertEqual(bt.next_frame(), 0)
                self.assertEqual(bt.submit_order(1, 0, 2.0), 0)
                self.assertEqual(bt.submit_order(2, 0, 1.0, 1, 95.0), 0)
                self.assertEqual(bt.next_frame(), 0)
                self.assertEqual(bt.positions()[0], 0)
                self.assertEqual(bt.next_frame(), 0)
                self.assertEqual(bt.positions()[0], 2)
                self.assertEqual(bt.next_frame(), 1)
                self.assertEqual(bt.order_status(2), EventKind.CANCELLED)
                fills = bt.events()[bt.events()["kind"] == EventKind.FILLED]
                self.assertEqual(float(fills[0]["price"]), 103)
                self.assertAlmostEqual(bt.cash(), 1000 - 206 * 1.0004)

    def test_protective_stop_takes_precedence_after_open(self):
        with bars([[100], [100]], high=[[100], [112]], low=[[100], [88]]) as data:
            with BarBacktest(data, 1000, records="full") as bt:
                self.assertEqual(bt.next_frame(), 0)
                self.assertEqual(bt.submit_order(1, 0, 2.0), 0)
                self.assertEqual(bt.submit_order(2, 0, -2.0, 1, 110.0, reduce_only=True, oco_group=9, parent=1), 0)
                self.assertEqual(bt.submit_order(3, 0, -2.0, 2, 90.0, reduce_only=True, oco_group=9, parent=1), 0)
                self.assertEqual(bt.next_frame(), 0)
                self.assertEqual(bt.order_status(2), EventKind.CANCELLED)
                self.assertEqual(bt.order_status(3), EventKind.FILLED)
                self.assertEqual(bt.positions()[0], 0)
                self.assertAlmostEqual(bt.cash(), 980 - 380 * 0.0004)

    def test_intrabar_parent_delays_protection_and_gap_price(self):
        with bars([[100], [100], [85]], high=[[100], [100], [85]], low=[[100], [80], [85]]) as data:
            with BarBacktest(data, 1000, records="full") as bt:
                bt.next_frame()
                self.assertEqual(bt.submit_order(10, 0, 1.0, 1, 95.0), 0)
                self.assertEqual(bt.submit_order(11, 0, -1.0, 2, 90.0, reduce_only=True, parent=10), 0)
                bt.next_frame()
                self.assertEqual(bt.positions()[0], 1)
                bt.next_frame()
                self.assertEqual(bt.positions()[0], 0)
                fills = bt.events()[bt.events()["kind"] == EventKind.FILLED]
                np.testing.assert_array_equal(fills["price"], [95, 85])

    def test_funding_at_next_open_and_settlement(self):
        with bars(
            [[100], [100], [110]], open_times=[0, 12, 22],
            assets=[BarAsset(0, leverage=2)],
            funding=[FundingEvent(12, 0, 0.001, 100), FundingEvent(22, 0, 0.001, 110)],
            settlements=[SettlementEvent(30, 0, 109)],
        ) as data:
            with BarBacktest(data, 1000, account="linear_perpetual") as bt:
                bt.next_frame()
                self.assertEqual(bt.rebalance_qty(np.array([2.0])), 0)
                bt.next_frame()
                bt.next_frame()
                self.assertAlmostEqual(bt.cash(), 1017.70)
                self.assertEqual(bt.positions()[0], 0)
                funding = bt.events()[bt.events()["kind"] == EventKind.FUNDING]
                np.testing.assert_allclose(funding["amount"], [0, -0.22])
                self.assertAlmostEqual(bt.snapshots()[-1]["funding_cash_flow"], -0.22)
                self.assertAlmostEqual(bt.snapshots()[-1]["fees"], 0.08)

    def test_equal_scale_and_asset_reorder(self):
        for ids in ([100, 200], [200, 100]):
            with bars([[100, 100], [100, 100]], assets=[BarAsset(i) for i in ids]) as data:
                with BarBacktest(data, 1000) as bt:
                    self.assertEqual(enter_once(bt.strategy, np.array([10.0, 10.0])), 1)
                    np.testing.assert_array_equal(bt.positions(), [4, 4])
                    self.assertAlmostEqual(bt.cash(), 199.68)
        self.assertTrue(enter_once.nopython_signatures)

    def test_shared_data_and_independent_threaded_engines(self):
        with bars([[100], [100], [100]]) as data:
            with BarBacktest(data, 1000) as first, BarBacktest(data, 1000) as second:
                data.close()
                with ThreadPoolExecutor(max_workers=2) as pool:
                    a = pool.submit(enter_once, first.strategy, np.array([1.0]))
                    b = pool.submit(enter_once, second.strategy, np.array([2.0]))
                    self.assertEqual((a.result(), b.result()), (1, 1))
                snapshot = first.positions()
                with self.assertRaises(ValueError):
                    snapshot[0] = 999
                self.assertEqual(first.position(0), 1)
                self.assertTrue(np.isnan(first.position(99)))
                np.testing.assert_array_equal(first.positions(), [1])
                np.testing.assert_array_equal(second.positions(), [2])
                self.assertEqual(first.rebalance_qty(np.array([[1.0]])), -4)
            self.assertEqual(first.strategy.next_frame(), -3)

    def test_weight_freezes_quantity_before_gap(self):
        for next_open in (100, 150):
            with bars([[100], [next_open]]) as data:
                with BarBacktest(data, 1000) as bt:
                    self.assertEqual(bt.next_frame(), 0)
                    self.assertEqual(bt.rebalance_weight(np.array([0.5])), 0)
                    self.assertEqual(bt.next_frame(), 0)
                    np.testing.assert_array_equal(bt.positions(), [5])
                    self.assertAlmostEqual(bt.cash(), 1000 - 5 * next_open * 1.0004)

    def test_perpetual_batch_reversal(self):
        with bars([[100], [100], [110]], assets=[BarAsset(0, leverage=2)]) as data:
            with BarBacktest(data, 1000, account="linear_perpetual", records="full") as bt:
                bt.next_frame()
                self.assertEqual(bt.rebalance_qty(np.array([2.0])), 0)
                bt.next_frame()
                self.assertEqual(bt.rebalance_qty(np.array([-3.0])), 0)
                bt.next_frame()
                self.assertEqual(bt.positions()[0], -3)
                self.assertAlmostEqual(bt.cash(), 1019.70)
                self.assertEqual(bt.position_history()[-1, 0]["average_price"], 110)
                self.assertEqual(bt.position_history()[-1, 0]["realized_pnl"], 20)

    def test_stale_mark_and_expiry(self):
        with bars([[100], [110], [np.nan], [120]], valid=[[1], [1], [0], [1]]) as data:
            with BarBacktest(data, 1000, records="full") as bt:
                bt.next_frame()
                self.assertEqual(bt.submit_order(1, 0, 1.0), 0)
                bt.next_frame()
                self.assertEqual(bt.submit_order(2, 0, 1.0, expires_at=30), 0)
                bt.next_frame()
                self.assertEqual(bt.order_status(2), EventKind.EXPIRED)
                self.assertEqual(bt.snapshots()[-1]["stale_positions"], 1)
                self.assertAlmostEqual(bt.equity(), 999.956)
                bt.next_frame()
                self.assertEqual(bt.positions()[0], 1)
                self.assertAlmostEqual(bt.equity(), 1009.956)

    def test_invalid_data(self):
        with self.assertRaises(ValueError):
            bars([[100]], high=[[99]])
        with self.assertRaises(ValueError):
            bars([[100]], valid=[[256]])
        with self.assertRaises(ValueError):
            bars([[100], [100]], open_times=[0, 5])


if __name__ == "__main__":
    unittest.main()
