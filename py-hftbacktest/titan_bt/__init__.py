"""Titan BT's Tick and Bar backtesting interfaces."""

import hftbacktest as _tick

from .bar import (
    BarAsset, BarBacktest, BarData, EventKind, FundingEvent, OrderKind,
    SettlementEvent, performance,
)

__all__ = [
    "BarAsset", "BarBacktest", "BarData", "EventKind", "FundingEvent", "OrderKind",
    "SettlementEvent", "performance",
]


def __getattr__(name):
    return getattr(_tick, name)
