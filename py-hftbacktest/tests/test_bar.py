import unittest
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numba import njit

from titan_bt import BarAsset, BarBacktest, BarData, EventKind, FundingEvent, OrderKind, SettlementEvent, performance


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

    def test_intrabar_order_does_not_use_other_asset_close(self):
        for columns in ([0, 1], [1, 0]):
            a, b = columns.index(0), columns.index(1)
            order = lambda values: np.array(values)[:, columns]
            with bars(
                order([[100, 100], [100, 100], [150, 100]]),
                open_=order([[100, 100], [100, 100], [100, 100]]),
                high=order([[100, 100], [100, 100], [150, 100]]),
                low=order([[100, 100], [100, 100], [100, 60]]),
                assets=[BarAsset(i, leverage=2, fee_rate=0) for i in columns],
            ) as data:
                with BarBacktest(data, 100, account="linear_perpetual") as bt:
                    self.assertEqual(bt.next_frame(), 0)
                    self.assertEqual(bt.submit_order(1, a, 1), 0)
                    self.assertEqual(bt.next_frame(), 0)
                    self.assertEqual(bt.submit_order(2, b, 2, OrderKind.LIMIT, 60), 0)
                    self.assertEqual(bt.next_frame(), 0)
                    self.assertEqual(bt.order_status(2), EventKind.REJECTED)
                    self.assertEqual(bt.position(b), 0)
                    self.assertEqual(bt.available_margin(), 75)

    def test_liquidation_cancels_pending_rebalance(self):
        with bars([[100], [100], [70]],
                  assets=[BarAsset(0, leverage=2, maintenance_rate=0.4, fee_rate=0)]) as data:
            with BarBacktest(data, 100, account="linear_perpetual", liquidation_fee=0) as bt:
                bt.next_frame()
                self.assertEqual(bt.submit_order(1, 0, 2), 0)
                bt.next_frame()
                self.assertEqual(bt.rebalance_qty(np.array([1.0])), 0)
                self.assertEqual(bt.next_frame(), 0)
                self.assertEqual(bt.position(0), 0)
                np.testing.assert_array_equal(
                    bt.events()["kind"], [EventKind.FILLED, EventKind.LIQUIDATION, EventKind.TARGET_MISS],
                )
                self.assertEqual(bt.snapshots()[-1]["liquidation_enabled"], 1)

    def test_bankruptcy_keeps_terminal_close_snapshot(self):
        with bars([[100], [100], [40]], open_=[[100], [100], [100]],
                  high=[[100], [100], [100]], low=[[100], [100], [40]],
                  assets=[BarAsset(0, leverage=2, fee_rate=0)]) as data:
            with BarBacktest(data, 100, account="linear_perpetual") as bt:
                bt.next_frame()
                self.assertEqual(bt.submit_order(1, 0, 2), 0)
                self.assertEqual(bt.next_frame(), 0)
                self.assertEqual(bt.next_frame(), -6)
                self.assertEqual(bt.next_frame(), -6)
                self.assertEqual(bt.snapshots()[-1]["equity"], -20)

    def test_intrabar_settlement_and_unpriced_delisting(self):
        for price in (120, None):
            with bars([[100], [100], [np.nan]], valid=[[1], [1], [0]],
                      settlements=[SettlementEvent(15, 0, price)]) as data:
                with BarBacktest(data, 1000) as bt:
                    bt.next_frame()
                    self.assertEqual(bt.submit_order(1, 0, 1), 0)
                    self.assertEqual(bt.next_frame(), 0)
                    events = bt.events()
                    self.assertEqual(events[0]["timestamp"], 10)
                    self.assertEqual(events[1]["timestamp"], 15)
                    self.assertEqual(bt.next_frame(), 0)
                    self.assertEqual(bt.next_frame(), 1)
                    if price is None:
                        self.assertEqual(bt.position(0), 1)
                        self.assertEqual(bt.snapshots()[-1]["incomplete"], 1)
                        self.assertEqual(bt.snapshots()[-1]["stale_positions"], 1)
                        self.assertEqual(events[1]["kind"], EventKind.UNPRICED_DELISTING)
                    else:
                        self.assertEqual(bt.position(0), 0)
                        self.assertAlmostEqual(bt.cash(), 1019.96)
                        self.assertEqual(bt.snapshots()[-1]["incomplete"], 0)
                        self.assertEqual(events[1]["kind"], EventKind.SETTLEMENT)

    def test_funding_marker_and_pnl_attribution(self):
        with bars([[100], [100], [105]], assets=[BarAsset(0, leverage=2)],
                  funding=[FundingEvent(15, 0, 0.01, 100)]) as data:
            with BarBacktest(data, 1000, account="linear_perpetual") as bt:
                bt.next_frame()
                self.assertEqual(bt.submit_order(1, 0, 1), 0)
                self.assertEqual(bt.next_frame(), 0)
                self.assertEqual(bt.next_frame(), 0)
                snaps = bt.snapshots()
                self.assertEqual(snaps[-1]["intrabar_funding_approximation"], 1)
                self.assertEqual(snaps[-1]["liquidation_enabled"], 0)
                metrics = performance(snaps, periods_per_year=2)
                self.assertAlmostEqual(metrics["turnover"], 100 / snaps["equity"][:2].mean())
                self.assertAlmostEqual(metrics["pnl_attribution"]["price_pnl"], 5)
                self.assertAlmostEqual(metrics["pnl_attribution"]["fees"], -0.04)
                self.assertAlmostEqual(metrics["pnl_attribution"]["funding"], -1)

    def test_future_prices_do_not_change_past_state(self):
        histories = []
        for future_price in (50, 1000):
            with bars([[100], [110], [future_price]]) as data:
                with BarBacktest(data, 1000) as bt:
                    bt.next_frame()
                    self.assertEqual(bt.rebalance_weight(np.array([0.5])), 0)
                    bt.next_frame()
                    histories.append(bt.snapshots())
        np.testing.assert_array_equal(*histories)

    def test_immutable_input_and_numba_query_buffers(self):
        @njit(nogil=True)
        def query(bt):
            assert bt.next_frame() == 0
            assert bt.submit_order(80, 0, 2) == 0
            assert bt.next_frame() == 0
            out = np.empty(1, dtype=np.float64)
            assert bt.positions_into(out) == 0
            assert bt.positions_into(np.empty(1, dtype=np.uint8)) < 0
            assert bt.positions_into(bt.positions()) < 0
            return out[0], bt.orders()

        p = np.frombuffer(np.array([100.0, 101.0]).tobytes(), dtype=np.float64).reshape(2, 1)
        with BarData([10, 20], [0, 10], p, p, p, p, np.ones_like(p), [BarAsset(0)]) as data:
            with BarBacktest(data, 1000) as bt:
                del p
                data.close()
                held, orders = query(bt.strategy)
                self.assertEqual(held, 2)
                self.assertEqual(orders["id"][0], 80)
                self.assertEqual(orders["status"][0], EventKind.FILLED)
                np.testing.assert_array_equal(bt.orders(), orders)

    def test_invalid_data(self):
        with self.assertRaises(ValueError):
            bars([[100]], high=[[99]])
        with self.assertRaises(ValueError):
            bars([[100]], valid=[[256]])
        with self.assertRaises(ValueError):
            bars([[100], [100]], open_times=[0, 5])


if __name__ == "__main__":
    unittest.main()
