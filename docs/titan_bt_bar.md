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

### Three-year five-minute benchmark

Engine revision `75b0c95`. Apple M1 Pro (10 CPU cores, 16 GB memory),
macOS 26.5.1 arm64, CPython 3.11.5, NumPy 2.2.6, Numba 0.61.2, and
Rust 1.94.1. The wheel used the Cargo dev profile with `opt-level=3`
overrides for `titan_bt` and `py-titan-bt`. Each command ran in a
separate process with one cash-account engine and Minimal records.

Each process registered 315,360 five-minute frames, then replayed the
entire panel twice. The cold pass includes Numba compilation. The hot pass
uses the compiled strategy. Replay time includes engine creation and snapshot
export. Registration time is measured after constructing the NumPy fixture.
Process wall time includes fixture construction, imports, both replays, and
exit. Peak RSS is the macOS process high-water mark, reported in MiB.

```sh
maturin build -m py-hftbacktest/Cargo.toml \
    --config 'profile.dev.package.titan_bt.opt-level=3' \
    --config 'profile.dev.package.py-titan-bt.opt-level=3'
# Install the built wheel into the benchmark's Python environment.
for assets in 500 2000; do
    for stride in 0 24 1; do
        /usr/bin/time -p python -u benchmarks/bar.py \
            --scenario five-minute-three-years --assets "$assets" \
            --stride "$stride" --instances 1
    done
done
```

| Assets | Rebalance interval (frames) | Registration (s) | Cold pass (s) | Cold asset-bars/s | Hot pass (s) | Hot asset-bars/s | Peak RSS (MiB) | Process wall time (s) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 500 | 0 (no trading) | 3.696 | 7.403 | 21,299,827 | 6.478 | 24,341,640 | 1,055.1 | 21.09 |
| 500 | 24 | 3.816 | 9.441 | 16,701,724 | 8.509 | 18,531,241 | 1,101.3 | 22.61 |
| 500 | 1 | 3.718 | 10.639 | 14,820,358 | 10.399 | 15,162,587 | 1,004.9 | 25.75 |
| 2,000 | 0 (no trading) | 15.675 | 25.891 | 24,360,387 | 24.066 | 26,207,981 | 2,464.0 | 69.82 |
| 2,000 | 24 | 18.345 | 33.570 | 18,787,937 | 32.595 | 19,350,046 | 1,888.7 | 87.28 |
| 2,000 | 1 | 15.050 | 41.202 | 15,307,928 | 41.904 | 15,051,550 | 2,459.2 | 100.87 |

The 500-asset panel contains 157,680,000 asset-bars. The 2,000-asset panel
contains 630,720,000. The fixture aliases all OHLCV columns to one immutable
float64 array and both masks to one immutable uint8 array. The shared panel
buffers have nominal sizes of 1.32 GiB and 5.29 GiB before timestamps and
records. RSS measures resident pages. It varies with system memory pressure
and cannot size a production workload with independent OHLCV columns, marks,
or factor matrices.

#### Bottleneck diagnosis

The no-trade hot pass scaled close to the panel size. Four times as many
asset-bars took 3.72 times as long. With 2,000 assets, submitting targets
every frame increased replay time from 24.07 s to 41.90 s. Registering that
panel took another 15.05–18.35 s per process. Registration validates the
entire panel even when the columns share immutable backing buffers.

A separate Rust-only probe at `opt-level=3` timed the same engine over
30,000 frames and 2,000 assets. These phase timings exclude the Python
binding, data registration, and snapshot export.

| Phase | No trading (s) | Every 24 frames (s) | Every frame (s) |
| --- | ---: | ---: | ---: |
| Engine advance | 2.024 | 2.667 | 3.053 |
| Opening and closing schedules, marks, and ordinary order scans | 2.007 | 2.212 | 2.288 |
| Batch execution within advance | 0.000 | 0.014 | 0.336 |
| Target submission outside advance | 0.000 | 0.014 | 0.330 |
| Account totals across all phases | 0.003 | 0.554 | 0.651 |

Account totals are nested inside the other timing buckets. In the no-trade
run, the dominant work was building the opening and closing lists,
traversing eligible assets, and updating marks. With positions held,
risk checks and snapshots also walk the active position book repeatedly.
This cost appeared even when targets were submitted only every 24 frames.
Submitting and executing a batch on every frame added several dense
asset scans for target sizing, position reductions, and cash checks. See [frame advance and target handling](../hftbacktest/src/barbacktest/engine.rs)
and [account totals](../hftbacktest/src/barbacktest/portfolio.rs).
