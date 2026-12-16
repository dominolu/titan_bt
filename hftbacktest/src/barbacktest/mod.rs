//! Deterministic OHLCV execution and single-currency portfolio accounting.

mod data;
mod engine;
mod matching;
mod portfolio;

pub use data::{
    Asset, BarData, BarInput, Column, Funding, Settlement, SharedBarInput, TerminalEvent,
};
pub use engine::{BarBacktest, Event, EventKind, RecordLevel, Snapshot, Target};
pub use matching::{Order, OrderKind};
pub use portfolio::{Account, AccountKind, Position};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Error {
    Data,
    Configuration,
    State,
    Order,
    Funds,
    Insolvent,
}

impl std::fmt::Display for Error {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(formatter, "{self:?}")
    }
}

impl std::error::Error for Error {}
