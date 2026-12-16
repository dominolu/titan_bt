"""Shared OHLCV data, portfolio backtests and Numba strategy handles."""

from ctypes import (
    CDLL, PyDLL, Structure, py_object, c_double, c_int64, c_uint8, c_uint64, c_void_p,
)
from dataclasses import dataclass
from enum import IntEnum
from weakref import finalize

import numpy as np
from numba import int64, types, uint64
from numba.experimental import jitclass
from numba.extending import intrinsic, overload

from hftbacktest import _hftbacktest

__all__ = [
    "BarAsset", "BarBacktest", "BarData", "EventKind", "FundingEvent",
    "OrderKind", "SettlementEvent", "performance",
]

_lib = CDLL(_hftbacktest.__file__)


def _native(name, arguments, result=c_int64):
    function = getattr(_lib, "titan_bar_" + name)
    function.argtypes = arguments
    function.restype = result
    return function


_data_create = PyDLL(_hftbacktest.__file__).titan_bar_data_create_immutable
_data_create.argtypes = [c_void_p, py_object, c_uint64]
_data_create.restype = c_int64
_data_close = _native("data_close", [c_uint64])
_create = _native("create", [c_uint64, c_uint8, c_double, c_uint8, c_uint8, c_double])
_close = _native("close", [c_uint64])
_next = _native("next", [c_uint64])
_index = _native("index", [c_uint64])
_time = _native("time", [c_uint64, c_void_p])
_number = _native("number", [c_uint64, c_uint8], c_double)
_position = _native("position", [c_uint64, c_uint64], c_double)
_positions = _native("positions", [c_uint64, c_void_p, c_uint64])
_target = _native("target", [c_uint64, c_void_p, c_uint64, c_uint8])
_order = _native("order", [
    c_uint64, c_uint64, c_uint64, c_double, c_uint8, c_double, c_uint8,
    c_int64, c_uint64, c_uint64,
])
_cancel = _native("cancel", [c_uint64, c_uint64])
_order_status = _native("order_status", [c_uint64, c_uint64])
_orders = _native("orders", [c_uint64, c_void_p, c_uint64])
_record_len = _native("record_len", [c_uint64, c_uint8])
_snapshots = _native("snapshots_extended", [c_uint64, c_void_p, c_uint64])
_events = _native("events", [c_uint64, c_void_p, c_uint64])
_history = _native("position_history", [c_uint64, c_void_p, c_uint64])

_I64_MIN = -(1 << 63)
_U64_MAX = np.uint64((1 << 64) - 1)


class OrderKind(IntEnum):
    MARKET = 0
    LIMIT = 1
    STOP = 2


class EventKind(IntEnum):
    SUBMITTED = 0
    FILLED = 1
    CANCELLED = 2
    EXPIRED = 3
    REJECTED = 4
    FUNDING = 5
    SETTLEMENT = 6
    LIQUIDATION = 7
    TARGET_MISS = 8
    UNPRICED_DELISTING = 9


class _DataInput(Structure):
    _fields_ = [
        ("frames", c_uint64), ("assets", c_uint64), ("timestamps", c_void_p),
        ("open_times", c_void_p), ("open", c_void_p), ("high", c_void_p),
        ("low", c_void_p), ("close", c_void_p), ("volume", c_void_p),
        ("valid", c_void_p), ("tradable", c_void_p), ("mark", c_void_p),
        ("metadata", c_void_p), ("num_funding", c_uint64), ("funding", c_void_p),
        ("num_settlements", c_uint64), ("settlements", c_void_p),
    ]


@dataclass(frozen=True)
class BarAsset:
    id: int
    multiplier: float = 1.0
    quantity_step: float = 1.0
    price_step: float = 0.01
    min_notional: float = 0.0
    fee_rate: float = 0.0004
    leverage: float = 1.0
    maintenance_rate: float = 0.0


@dataclass(frozen=True)
class FundingEvent:
    timestamp: int
    asset: int
    rate: float
    mark_price: float


@dataclass(frozen=True)
class SettlementEvent:
    timestamp: int
    asset: int
    price: float | None


_ASSET = np.dtype(
    [("id", "u8")] + [(name, "f8") for name in (
        "multiplier", "quantity_step", "price_step", "min_notional", "fee_rate",
        "leverage", "maintenance_rate",
    )],
    align=True,
)
_INPUT_EVENT = np.dtype(
    [("timestamp", "i8"), ("asset", "u8"), ("price", "f8"), ("rate", "f8")],
    align=True,
)
_SNAPSHOT = np.dtype([
    ("timestamp", "i8"), ("cash", "f8"), ("equity", "f8"), ("gross_exposure", "f8"),
    ("net_exposure", "f8"), ("initial_margin", "f8"), ("available_margin", "f8"),
    ("stale_positions", "u8"), ("fees", "f8"), ("funding_cash_flow", "f8"),
    ("traded_notional", "f8"), ("liquidation_enabled", "u8"),
    ("intrabar_funding_approximation", "u8"), ("incomplete", "u8"),
], align=True)
_EVENT = np.dtype([
    ("timestamp", "i8"), ("asset", "u8"), ("order", "u8"), ("kind", "u8"),
    ("quantity", "f8"), ("price", "f8"), ("amount", "f8"),
], align=True)
_ORDER_STATUS = np.dtype([("id", "u8"), ("status", "u8")], align=True)
_POSITION = np.dtype([
    ("quantity", "f8"), ("average_price", "f8"), ("realized_pnl", "f8"),
    ("mark", "f8"), ("stale", "u8"),
], align=True)


def _check(code):
    if code < 0:
        messages = {
            -1: "invalid bar data or buffer", -2: "invalid account or asset configuration",
            -3: "backtest handle or state is unavailable", -4: "invalid order or target",
            -5: "insufficient funds", -6: "account equity exhausted", -7: "native engine failure",
        }
        raise ValueError(messages.get(code, f"unknown native status {code}"))
    return code


def _column(value, dtype, shape):
    source = np.asarray(value)
    if source.shape != shape:
        raise ValueError(f"expected array of shape {shape}, got {source.shape}")
    if dtype == "i8" and (
        source.dtype.kind not in "iu"
        or (source.dtype.kind == "u" and np.any(source > np.iinfo(np.int64).max))
    ):
        raise ValueError("timestamps must be integer UTC nanoseconds in the int64 range")
    if dtype == "u1" and (
        source.dtype.kind not in "biu"
        or (source.dtype.itemsize != 1 or source.dtype.kind == "i")
        and np.any((source != 0) & (source != 1))
    ):
        raise ValueError("mask values must be boolean or 0/1 integers")
    return np.require(source, dtype=dtype, requirements=["C", "A"])


def _bytes_owner(array):
    owner = array
    while isinstance(owner, (np.ndarray, memoryview)):
        owner = owner.base if isinstance(owner, np.ndarray) else owner.obj
    return owner if isinstance(owner, bytes) else None


class BarData:
    """Register time-major OHLCV once for use by multiple native engines.

    Use per-asset opening timestamps or a single opening timestamp per frame.
    Funding and settlement asset numbers refer to the column index. Input arrays
    must remain stable during construction. Columns backed by immutable bytes
    are borrowed, and other columns are copied once into native storage.
    """

    def __init__(
        self, timestamps, open_times, open_, high, low, close, volume, assets, *,
        valid=None, tradable=None, mark_price=None, funding=(), settlements=(),
    ):
        from ctypes import byref, cast

        assets = tuple(assets)
        times = _column(timestamps, "i8", (len(timestamps),))
        shape = (len(times), len(assets))
        starts = np.asarray(open_times)
        expected = (shape[0],) if starts.ndim == 1 else shape
        starts = _column(starts, "i8", expected)
        prices = [_column(field, "f8", shape) for field in (open_, high, low, close, volume)]
        mask = np.ones(shape, dtype="u1") if valid is None else _column(valid, "u1", shape)
        trade = mask if tradable is None else _column(tradable, "u1", shape)
        mark = None if mark_price is None else _column(mark_price, "f8", shape)
        meta = np.array([tuple(getattr(asset, key) for key in _ASSET.names) for asset in assets], dtype=_ASSET)
        funding_array = np.array(
            [(e.timestamp, e.asset, e.mark_price, e.rate) for e in funding], dtype=_INPUT_EVENT,
        )
        settlement_array = np.array(
            [(e.timestamp, e.asset, 0.0 if e.price is None else e.price, e.price is None)
             for e in settlements], dtype=_INPUT_EVENT,
        )
        descriptor = _DataInput(
            *shape, times.ctypes.data, starts.ctypes.data, *(p.ctypes.data for p in prices),
            mask.ctypes.data, trade.ctypes.data, None if mark is None else mark.ctypes.data,
            meta.ctypes.data, len(funding_array), funding_array.ctypes.data,
            len(settlement_array), settlement_array.ctypes.data,
        )
        columns = (times, starts, *prices, mask, trade, mark)
        owners = tuple(_bytes_owner(column) for column in columns)
        self._handle = _check(_data_create(cast(byref(descriptor), c_void_p), owners, starts.size))
        self.num_assets = shape[1]
        self._finalize = finalize(self, _data_close, self._handle)

    def close(self):
        self._finalize()

    def __enter__(self):
        if not self._finalize.alive:
            raise ValueError("bar data handle is closed")
        return self

    def __exit__(self, *_):
        self.close()


@intrinsic
def _readonly_array(typing_context, array):
    signature = array.copy(readonly=True)(array)

    def codegen(context, builder, sig, args):
        value, = args
        # The return value owns a reference to the same detached allocation.
        context.nrt.incref(builder, sig.args[0], value)
        return value

    return signature, codegen


def _copy_positions(handle, output):
    if (not isinstance(output, np.ndarray) or output.ndim != 1
            or output.dtype != np.dtype(np.float64) or not output.flags.c_contiguous
            or not output.flags.writeable or not output.flags.aligned):
        return -1
    return _positions(handle, output.ctypes.data, len(output))


@overload(_copy_positions)
def _copy_positions_numba(handle, output):
    if (isinstance(output, types.Array) and output.ndim == 1
            and output.dtype == types.float64 and output.layout == "C"
            and output.mutable):
        def copy(handle, output):
            return _positions(handle, output.ctypes.data, len(output))
        return copy

    def invalid_buffer(handle, output):
        return -1
    return invalid_buffer


@jitclass([("_handle", uint64), ("num_assets", int64)])
class _StrategyHandle:
    def __init__(self, handle, num_assets):
        self._handle = handle
        self.num_assets = num_assets

    def next_frame(self):
        return _next(self._handle)

    @property
    def time_index(self):
        return _index(self._handle)

    @property
    def timestamp(self):
        result = np.empty(1, dtype=np.int64)
        if _time(self._handle, result.ctypes.data) != 0:
            raise ValueError("no current bar timestamp")
        return result[0]

    def equity(self):
        return _number(self._handle, np.uint8(0))

    def cash(self):
        return _number(self._handle, np.uint8(1))

    def available_margin(self):
        return _number(self._handle, np.uint8(2))

    def position(self, asset):
        return _position(self._handle, asset)

    def positions_into(self, output):
        return _copy_positions(self._handle, output)

    def positions(self):
        result = np.empty(self.num_assets, dtype=np.float64)
        if self.positions_into(result) != 0:
            raise ValueError("backtest positions are unavailable")
        return _readonly_array(result)

    def rebalance_qty(self, quantities):
        if quantities.ndim != 1:
            return -4
        values = np.ascontiguousarray(np.asarray(quantities, dtype=np.float64))
        return _target(self._handle, values.ctypes.data, len(values), np.uint8(0))

    def rebalance_weight(self, weights):
        if weights.ndim != 1:
            return -4
        values = np.ascontiguousarray(np.asarray(weights, dtype=np.float64))
        return _target(self._handle, values.ctypes.data, len(values), np.uint8(1))

    def submit_order(
        self, order_id, asset, quantity, kind=0, price=0.0, reduce_only=False,
        expires_at=_I64_MIN, oco_group=_U64_MAX, parent=_U64_MAX,
    ):
        return _order(
            self._handle, order_id, asset, quantity, kind, price, reduce_only,
            expires_at, oco_group, parent,
        )

    def cancel_order(self, order_id):
        return _cancel(self._handle, order_id)

    def order_status(self, order_id):
        return _order_status(self._handle, order_id)

    def orders(self):
        count = _record_len(self._handle, np.uint8(3))
        if count < 0:
            raise ValueError("backtest orders are unavailable")
        result = np.empty(count, dtype=_ORDER_STATUS)
        if _orders(self._handle, result.ctypes.data, count) != 0:
            raise ValueError("backtest orders changed during the query")
        return _readonly_array(result)


class BarBacktest:
    """Owns an engine. Pass its strategy property to an @njit function.

    The engine serializes calls on a single instance. Separate engines can read
    one BarData concurrently. Positions returned to Numba are detached snapshots.
    """

    def __init__(
        self, data, cash, *, account="cash", records="standard", liquidation_fee=None,
    ):
        account_code = {"cash": 0, "linear_perpetual": 1}[account]
        level = {"minimal": 0, "standard": 1, "full": 2}[records]
        handle = _check(_create(
            data._handle, account_code, cash, level, liquidation_fee is not None,
            0.0 if liquidation_fee is None else liquidation_fee,
        ))
        self._handle = handle
        self.num_assets = data.num_assets
        self.liquidation_enabled = account_code == 1 and liquidation_fee is not None
        self.strategy = _StrategyHandle(handle, data.num_assets)
        self._finalize = finalize(self, _close, handle)

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return getattr(self.strategy, name)

    def positions_into(self, output):
        return _copy_positions(self._handle, output)

    def positions(self):
        result = self.strategy.positions()
        result.setflags(write=False)
        return result

    def submit_order(
        self, order_id, asset, quantity, kind=OrderKind.MARKET, price=0.0, *,
        reduce_only=False, expires_at=None, oco_group=None, parent=None,
    ):
        return self.strategy.submit_order(
            order_id, asset, quantity, int(kind), price, reduce_only,
            _I64_MIN if expires_at is None else expires_at,
            _U64_MAX if oco_group is None else oco_group,
            _U64_MAX if parent is None else parent,
        )

    def _records(self, kind, native, dtype):
        frames = _check(_record_len(self._handle, kind))
        shape = (frames, self.num_assets) if kind == 2 else frames
        output = np.empty(shape, dtype=dtype)
        _check(native(self._handle, output.ctypes.data, frames))
        return output

    def snapshots(self):
        return self._records(0, _snapshots, _SNAPSHOT)

    def events(self):
        return self._records(1, _events, _EVENT)

    def orders(self):
        return self._records(3, _orders, _ORDER_STATUS)

    def position_history(self):
        return self._records(2, _history, _POSITION)

    def close(self):
        self._finalize()

    def __enter__(self):
        if not self._finalize.alive:
            raise ValueError("backtest is closed")
        return self

    def __exit__(self, *_):
        self.close()


def performance(snapshots, *, periods_per_year):
    """Annualized returns and turnover, and P&L in account currency."""
    equity = np.asarray(snapshots["equity"], dtype=np.float64)
    if periods_per_year <= 0 or not np.isfinite(periods_per_year):
        raise ValueError("periods_per_year must be positive and finite")
    result = {
        "cagr": np.nan, "sharpe": np.nan, "max_drawdown": np.nan,
        "turnover": np.nan, "annualized_turnover": np.nan,
        "pnl_attribution": {"price_pnl": np.nan, "fees": np.nan, "funding": np.nan},
    }
    if len(equity) < 2:
        return result
    if not np.all(np.isfinite(equity) & (equity > 0.0)):
        raise ValueError("performance requires finite positive equity")
    returns = equity[1:] / equity[:-1] - 1
    deviation = np.std(returns, ddof=1) if len(returns) > 1 else np.nan
    result.update({
        "cagr": (equity[-1] / equity[0]) ** (periods_per_year / len(returns)) - 1,
        "sharpe": np.sqrt(periods_per_year) * np.mean(returns) / deviation if deviation > 0 else np.nan,
        "max_drawdown": np.max(1 - equity / np.maximum.accumulate(equity)),
    })
    columns = snapshots.dtype.names or ()
    if "traded_notional" in columns:
        notional = snapshots["traded_notional"]
        result["turnover"] = (notional[-1] - notional[0]) / equity[:-1].mean()
        result["annualized_turnover"] = result["turnover"] * periods_per_year / len(returns)
    if "fees" in columns and "funding_cash_flow" in columns:
        fees = snapshots["fees"][0] - snapshots["fees"][-1]
        funding = snapshots["funding_cash_flow"][-1] - snapshots["funding_cash_flow"][0]
        result["pnl_attribution"] = {
            "price_pnl": equity[-1] - equity[0] - fees - funding,
            "fees": fees,
            "funding": funding,
        }
    return result
