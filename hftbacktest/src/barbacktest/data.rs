use std::{ops::Deref, sync::Arc};

use super::Error;

#[derive(Clone, Debug)]
pub struct Asset {
    pub id: u64,
    pub multiplier: f64,
    pub quantity_step: f64,
    pub price_step: f64,
    pub min_notional: f64,
    pub fee_rate: f64,
    pub leverage: f64,
    pub maintenance_rate: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct Funding {
    pub timestamp: i64,
    pub asset: usize,
    pub rate: f64,
    pub mark: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct Settlement {
    pub timestamp: i64,
    pub asset: usize,
    pub price: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct TerminalEvent {
    pub timestamp: i64,
    pub asset: usize,
    pub price: Option<f64>,
}

pub enum Column<T> {
    Owned(Vec<T>),
    Shared(Arc<dyn AsRef<[T]> + Send + Sync>),
}

impl<T> Deref for Column<T> {
    type Target = [T];

    fn deref(&self) -> &[T] {
        match self {
            Self::Owned(values) => values,
            Self::Shared(values) => values.as_ref().as_ref(),
        }
    }
}

pub struct BarInput<Times = Vec<i64>, Values = Vec<f64>, Mask = Vec<u8>, End = Settlement> {
    pub timestamps: Times,
    pub open_times: Times,
    pub open: Values,
    pub high: Values,
    pub low: Values,
    pub close: Values,
    pub volume: Values,
    pub valid: Mask,
    pub tradable: Mask,
    pub mark: Option<Values>,
    pub assets: Vec<Asset>,
    pub funding: Vec<Funding>,
    pub settlements: Vec<End>,
}

pub type SharedBarInput = BarInput<Column<i64>, Column<f64>, Column<u8>, TerminalEvent>;

pub struct BarData(pub(super) SharedBarInput, pub(super) Vec<usize>);

impl BarData {
    pub fn new(input: BarInput) -> Result<Self, Error> {
        Self::from_columns(BarInput {
            timestamps: Column::Owned(input.timestamps),
            open_times: Column::Owned(input.open_times),
            open: Column::Owned(input.open),
            high: Column::Owned(input.high),
            low: Column::Owned(input.low),
            close: Column::Owned(input.close),
            volume: Column::Owned(input.volume),
            valid: Column::Owned(input.valid),
            tradable: Column::Owned(input.tradable),
            mark: input.mark.map(Column::Owned),
            assets: input.assets,
            funding: input.funding,
            settlements: input
                .settlements
                .into_iter()
                .map(|event| TerminalEvent {
                    timestamp: event.timestamp,
                    asset: event.asset,
                    price: Some(event.price),
                })
                .collect(),
        })
    }

    pub fn from_columns(mut input: SharedBarInput) -> Result<Self, Error> {
        let n = input.assets.len();
        let size = n.checked_mul(input.timestamps.len()).ok_or(Error::Data)?;
        if n == 0
            || input.timestamps.windows(2).any(|p| p[0] >= p[1])
            || [
                &input.open,
                &input.high,
                &input.low,
                &input.close,
                &input.volume,
            ]
            .iter()
            .any(|column| column.len() != size)
            || input.mark.as_ref().is_some_and(|mark| mark.len() != size)
            || ![size, input.timestamps.len()].contains(&input.open_times.len())
            || [input.valid.len(), input.tradable.len()]
                .iter()
                .any(|length| *length != size)
        {
            return Err(Error::Data);
        }
        let mut ids = std::collections::BTreeSet::new();
        for asset in &input.assets {
            if !ids.insert(asset.id)
                || ![
                    asset.multiplier,
                    asset.quantity_step,
                    asset.price_step,
                    asset.leverage,
                ]
                .into_iter()
                .all(positive)
                || !nonnegative(asset.min_notional)
                || !nonnegative(asset.fee_rate)
                || !nonnegative(asset.maintenance_rate)
                || asset.leverage < 1.0
                || asset.maintenance_rate > asset.leverage.recip()
            {
                return Err(Error::Configuration);
            }
        }
        let open_column = |row: usize| {
            if input.open_times.len() == input.timestamps.len() {
                row / n
            } else {
                row
            }
        };
        for i in 0..size {
            let frame = i / n;
            if input.valid[i] > 1 || input.tradable[i] > input.valid[i] {
                return Err(Error::Data);
            }
            if input.valid[i] == 0 {
                continue;
            }
            let (o, h, l, c, v) = (
                input.open[i],
                input.high[i],
                input.low[i],
                input.close[i],
                input.volume[i],
            );
            if ![o, h, l, c].into_iter().all(positive)
                || l > o.min(c)
                || h < o.max(c)
                || !nonnegative(v)
                || input.open_times[open_column(i)] >= input.timestamps[frame]
                || (frame > 0 && input.open_times[open_column(i)] < input.timestamps[frame - 1])
                || input.mark.as_ref().is_some_and(|mark| !positive(mark[i]))
            {
                return Err(Error::Data);
            }
        }
        input.funding.sort_by_key(|event| {
            (
                event.timestamp,
                input.assets.get(event.asset).map(|asset| asset.id),
            )
        });
        input.settlements.sort_by_key(|event| {
            (
                event.timestamp,
                input.assets.get(event.asset).map(|asset| asset.id),
            )
        });
        let mut terminated = vec![None; n];
        for event in &input.settlements {
            if event.asset >= n
                || event.price.is_some_and(|price| !positive(price))
                || !in_range(&input.timestamps, event.timestamp)
                || terminated[event.asset].replace(event.timestamp).is_some()
            {
                return Err(Error::Data);
            }
        }
        if input.funding.iter().any(|event| {
            event.asset >= n
                || !event.rate.is_finite()
                || !positive(event.mark)
                || !in_range(&input.timestamps, event.timestamp)
                || terminated[event.asset].is_some_and(|time| event.timestamp > time)
        }) || input
            .funding
            .windows(2)
            .any(|pair| (pair[0].timestamp, pair[0].asset) == (pair[1].timestamp, pair[1].asset))
        {
            return Err(Error::Data);
        }
        for (asset, time) in terminated.into_iter().enumerate() {
            if let Some(time) = time {
                if input.timestamps.iter().enumerate().any(|(frame, _)| {
                    let row = frame * n + asset;
                    input.tradable[row] != 0 && input.open_times[open_column(row)] >= time
                }) {
                    return Err(Error::Data);
                }
            }
        }
        let mut asset_order: Vec<_> = (0..n).collect();
        asset_order.sort_unstable_by_key(|&asset| input.assets[asset].id);
        Ok(Self(input, asset_order))
    }

    pub(super) fn open_time(&self, row: usize) -> i64 {
        let input = &self.0;
        let index = if input.open_times.len() == input.timestamps.len() {
            row / self.num_assets()
        } else {
            row
        };
        input.open_times[index]
    }

    pub fn num_assets(&self) -> usize {
        self.0.assets.len()
    }
}

fn in_range(times: &[i64], time: i64) -> bool {
    times.last().is_some_and(|last| time <= *last)
}

pub(super) fn positive(value: f64) -> bool {
    value.is_finite() && value > 0.0
}

pub(super) fn nonnegative(value: f64) -> bool {
    value.is_finite() && value >= 0.0
}
