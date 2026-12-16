# Titan BT Bar backtesting

The project builds the `titan_bt` Python distribution and Rust package. The Rust library target remains `hftbacktest` for the upstream Tick examples and dependents. The Python wheel includes both import packages.

```sh
python -m pip install ./py-hftbacktest
python examples/bar/strategies.py
python -m unittest discover -s py-hftbacktest/tests -p 'test_bar.py'
python benchmarks/bar.py --assets 100 --frames 10000 --instances 2
```

Construct one `BarData` from aligned time-major NumPy arrays. Use UTC nanoseconds for the frame close and actual asset opening times. Each data registration copies once into immutable native columns. Instances share that allocation. Pass the engine's `strategy` to an `@njit(nogil=True)` function and manage the owning `BarBacktest` with a context manager. Separate instances can run on separate threads. `positions()` returns a read-only detached array. The engine handle becomes invalid after close.

Use dense contiguous vectors for quantity or weight targets. Zero means flatten. A signal sees the completed frame and can only place orders or targets for a later frame. Sparse funding and terminal settlement events identify assets by column index. Asset IDs control deterministic group execution order. Delistings and terminated contracts require a terminal settlement supplied with the data. A gap in the validity mask alone represents missing data.

## Execution

- Market waits through invalid or nontradable frames. Order expiry is optional and inclusive at the given timestamp. The engine cancels live orders at EOF and marks the portfolio without forcing a close.
- Open events are handled in timestamp order. Funding and settlement due at that time precede orders. Intrabar touches are modeled at the frame close, after timestamped funding and settlement. Standard records include fills, funding and target misses. Full records add order events and position history. Minimal records include a per-frame equity and account snapshot.
- Opening fills can activate children within the frame. Intrabar entry fills activate children from the next frame. Stop protection wins an ambiguous intrabar overlap with take-profit. Supply parent IDs and an OCO group for linked exits.
- Independent orders use ascending ID at the same execution phase, with protective stops first. Batch targets use the next frame. For each distinct open time, independent orders run first, then the batch closes or reduces positions, computes available funds and proportionally scales increases. Unfilled targets are recorded and a new target replaces any pending batch.
- The cash account is long-only. The perpetual account supports signed linear positions with one collateral currency. New exposure is checked against fees and available initial margin, including estimated reserves for other working orders. Closing/reducing positions releases margin.
- Pass `liquidation_fee` to enable simplified initial-open and close-sampled cross-margin liquidation for linear perpetuals. The fee is added to the asset execution fee. Maintenance rates come from asset metadata. Only currently tradable positions are liquidated. Equity exhaustion terminates the run.
- Advance returns 0 for a frame, 1 for EOF and negative codes for errors. Invalid orders or targets return -4. An accepted order that subsequently fails an execution check receives rejected status. Records can be read after EOF and before closing the engine.

Performance annualization takes explicit `periods_per_year`; the strategy should use inputs aligned to their actual availability. The examples build synthetic input for trend, pair spread, cross-sectional momentum, breakout and funding carry.
