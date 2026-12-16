# Titan BT Bar backtesting

The project builds the `titan_bt` Python distribution and Rust package. The Rust library target remains `hftbacktest` for the upstream Tick examples and dependents. The Python wheel includes both import packages.

```sh
python -m pip install ./py-hftbacktest
python examples/bar/strategies.py
python -m unittest discover -s py-hftbacktest/tests -p 'test_bar.py'
python benchmarks/bar.py --assets 100 --frames 10000 --instances 2
```

Construct one `BarData` from aligned time-major NumPy arrays. Use UTC nanoseconds for the frame close and actual asset opening times. A frame may use one shared opening time or separate opening times for each asset. NumPy columns backed by immutable Python `bytes` can be shared directly with Rust. Mutable inputs and mmap arrays are copied once into immutable native columns. Engines retain their backing storage and share it across instances. Pass the engine's `strategy` to an `@njit(nogil=True)` function and manage the owning `BarBacktest` with a context manager. Separate instances can run on separate threads. `positions()` returns a read-only detached array. Reuse a writable contiguous float64 array with `positions_into(out)` to avoid an allocation per strategy step. `orders()` returns IDs and statuses in ascending ID order. The engine handle becomes invalid after close.

Use dense contiguous vectors for quantity or weight targets. Zero means flatten. A signal sees the completed frame and can only place orders or targets for a later frame. Sparse funding and terminal settlement events identify assets by column index. Asset IDs control deterministic group execution order. Supply a terminal event for a known delisting. `SettlementEvent(..., price=None)` marks the run incomplete and retains any remaining exposure at its last available mark. An event with a positive settlement price closes the position. The last tradable bar may open before the event and close after it. A gap in the validity mask alone represents missing data.

## Execution

- Market waits through invalid or nontradable frames. Order expiry is optional and inclusive at the given timestamp. The engine cancels live orders at EOF and marks the portfolio without forcing a close.
- Open events are handled in timestamp order. Funding and settlement due at that time precede orders. Intrabar touches are modeled at the frame close, after timestamped funding and settlement. All intrabar matches run before any close mark is published to the engine. Assets that compete for shared collateral at the same phase are processed by stable asset ID. Snapshots record whether an intrabar funding approximation was used. Standard records include fills, funding and target misses. Full records add order events and position history. Minimal records include a per-frame equity and account snapshot.
- Opening fills can activate children within the frame. Intrabar entry fills activate children from the next frame. Stop protection wins an ambiguous intrabar overlap with take-profit. Supply parent IDs and an OCO group for linked exits.
- Independent orders use ascending ID at the same execution phase, with protective stops first. Batch targets use the next frame. For each distinct open time, independent orders run first, then the batch closes or reduces positions, computes available funds and proportionally scales increases. Unfilled targets are recorded and a new target replaces any pending batch.
- The cash account is long-only. The perpetual account supports signed linear positions with one collateral currency. New exposure is checked against fees and available initial margin, including estimated reserves for other working orders. Closing/reducing positions releases margin.
- Pass `liquidation_fee` to enable simplified initial-open and close-sampled cross-margin liquidation for linear perpetuals. The fee is added to the asset execution fee. Maintenance rates come from asset metadata. Only positions tradable at that sample are liquidated. A maintenance breach cancels working orders and the pending batch for the entire account. A later strategy decision may submit new orders. Equity exhaustion terminates the run and retains the terminal snapshot. Snapshots record whether liquidation was enabled.
- Advance returns 0 for a frame, 1 for EOF and negative codes for errors. Invalid orders or targets return -4. An accepted order that subsequently fails an execution check receives rejected status. Records can be read after EOF and before closing the engine.

Performance annualization takes explicit `periods_per_year`. Turnover divides gross executed notional by mean starting equity per period. P&L attribution splits the equity change into price P&L, signed fees and funding. The strategy should use inputs aligned to their actual availability. The examples build synthetic input for trend, pair spread, cross-sectional momentum, breakout and funding carry.

## Benchmark workloads

Use `--scenario minute-year`, `--scenario five-minute-three-years --assets 500` or
`--scenario daily-decade` to select the corresponding synthetic workload.
Pass `--stride 0` for no trades, `--stride 24` for periodic rebalancing and
`--stride 1` for every frame. `--instances` runs independent simulations on
the same registered data. Inputs reuse an immutable price array across OHLCV
columns, so peak RSS represents the synthetic layout. The daily preset uses
weekdays and 2,520 sessions.
