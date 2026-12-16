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

pub struct BarInput {
    pub timestamps: Vec<i64>,
    pub open_times: Vec<i64>,
    pub open: Vec<f64>,
    pub high: Vec<f64>,
    pub low: Vec<f64>,
    pub close: Vec<f64>,
    pub volume: Vec<f64>,
    pub valid: Vec<u8>,
    pub tradable: Vec<u8>,
    pub mark: Option<Vec<f64>>,
    pub assets: Vec<Asset>,
    pub funding: Vec<Funding>,
    pub settlements: Vec<Settlement>,
}

pub struct BarData(pub(super) BarInput);

impl BarData {
    pub fn new(mut input: BarInput) -> Result<Self, Error> {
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
            || [
                input.open_times.len(),
                input.valid.len(),
                input.tradable.len(),
            ]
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
                || input.open_times[i] >= input.timestamps[frame]
                || (frame > 0 && input.open_times[i] < input.timestamps[frame - 1])
                || input.mark.as_ref().is_some_and(|mark| !positive(mark[i]))
            {
                return Err(Error::Data);
            }
        }
        input
            .funding
            .sort_by_key(|event| (event.timestamp, event.asset));
        input
            .settlements
            .sort_by_key(|event| (event.timestamp, event.asset));
        let mut terminated = vec![None; n];
        for event in &input.settlements {
            if event.asset >= n
                || !positive(event.price)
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
                if input
                    .timestamps
                    .iter()
                    .enumerate()
                    .any(|(frame, close)| *close > time && input.tradable[frame * n + asset] != 0)
                {
                    return Err(Error::Data);
                }
            }
        }
        Ok(Self(input))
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
