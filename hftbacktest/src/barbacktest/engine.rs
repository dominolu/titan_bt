use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

use super::{
    Account, AccountKind, BarData, Error, Order, OrderKind,
    data::{nonnegative, positive},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RecordLevel {
    Minimal,
    Standard,
    Full,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u8)]
pub enum EventKind {
    Submitted,
    Filled,
    Cancelled,
    Expired,
    Rejected,
    Funding,
    Settlement,
    Liquidation,
    TargetMiss,
    UnpricedDelisting,
}

#[derive(Clone, Copy, Debug)]
pub struct Event {
    pub timestamp: i64,
    pub asset: usize,
    pub order: Option<u64>,
    pub kind: EventKind,
    pub quantity: f64,
    pub price: f64,
    /// Fee for executions; signed cash flow for funding.
    pub amount: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct Snapshot {
    pub timestamp: i64,
    pub cash: f64,
    pub equity: f64,
    pub gross_exposure: f64,
    pub net_exposure: f64,
    pub initial_margin: f64,
    pub available_margin: f64,
    pub stale_positions: usize,
    pub fees: f64,
    pub funding_cash_flow: f64,
    pub traded_notional: f64,
    pub liquidation_enabled: bool,
    pub intrabar_funding_approximation: bool,
    pub incomplete: bool,
}

pub enum Target<'a> {
    Quantity(&'a [f64]),
    Weight(&'a [f64]),
}

#[derive(Clone, Copy)]
struct Pending {
    order: Order,
    active_frame: Option<usize>,
}

pub struct BarBacktest {
    data: Arc<BarData>,
    account: Account,
    frame: Option<usize>,
    orders: BTreeMap<u64, Pending>,
    asset_orders: Vec<BTreeSet<u64>>,
    order_status: BTreeMap<u64, EventKind>,
    target: Option<Vec<f64>>,
    funding: usize,
    fees: f64,
    funding_cash_flow: f64,
    traded_notional: f64,
    intrabar_funding_approximation: bool,
    incomplete: bool,
    settlement: usize,
    terminated: Vec<bool>,
    level: RecordLevel,
    liquidation_fee: Option<f64>,
    ended: bool,
    failure: Option<Error>,
    pub snapshots: Vec<Snapshot>,
    pub events: Vec<Event>,
    pub position_history: Vec<Vec<super::Position>>,
}

impl BarBacktest {
    pub fn new(
        data: Arc<BarData>,
        kind: AccountKind,
        cash: f64,
        level: RecordLevel,
        liquidation_fee: Option<f64>,
    ) -> Result<Self, Error> {
        if liquidation_fee.is_some_and(|fee| !nonnegative(fee))
            || (kind == AccountKind::Cash && !data.0.funding.is_empty())
        {
            return Err(Error::Configuration);
        }
        let n = data.num_assets();
        Ok(Self {
            data,
            account: Account::new(kind, cash, n)?,
            frame: None,
            orders: BTreeMap::new(),
            asset_orders: vec![BTreeSet::new(); n],
            order_status: BTreeMap::new(),
            target: None,
            funding: 0,
            fees: 0.0,
            funding_cash_flow: 0.0,
            traded_notional: 0.0,
            intrabar_funding_approximation: false,
            incomplete: false,
            settlement: 0,
            terminated: vec![false; n],
            level,
            liquidation_fee,
            ended: false,
            failure: None,
            snapshots: Vec::new(),
            events: Vec::new(),
            position_history: Vec::new(),
        })
    }

    pub fn frame(&self) -> Option<usize> {
        self.frame
    }

    pub fn num_assets(&self) -> usize {
        self.account.positions.len()
    }

    pub fn positions(&self) -> &[super::Position] {
        &self.account.positions
    }

    pub fn timestamp(&self) -> Option<i64> {
        self.frame.map(|frame| self.data.0.timestamps[frame])
    }

    pub fn order_status(&self, id: u64) -> Option<EventKind> {
        self.order_status.get(&id).copied()
    }

    pub fn orders(&self) -> impl ExactSizeIterator<Item = (u64, EventKind)> + '_ {
        self.order_status.iter().map(|(&id, &kind)| (id, kind))
    }

    pub fn liquidation_enabled(&self) -> bool {
        self.account.kind == AccountKind::LinearPerpetual && self.liquidation_fee.is_some()
    }

    pub fn snapshot(&self) -> Snapshot {
        self.snapshot_at(self.timestamp().unwrap_or_default())
    }

    fn snapshot_at(&self, timestamp: i64) -> Snapshot {
        let (equity, gross, net, margin, _) = self.account.totals(&self.data.0.assets);
        Snapshot {
            timestamp,
            cash: self.account.cash,
            equity,
            gross_exposure: gross,
            net_exposure: net,
            initial_margin: margin,
            available_margin: self.available() - self.reserved(None),
            fees: self.fees,
            funding_cash_flow: self.funding_cash_flow,
            traded_notional: self.traded_notional,
            liquidation_enabled: self.liquidation_enabled(),
            intrabar_funding_approximation: self.intrabar_funding_approximation,
            incomplete: self.incomplete,
            stale_positions: self
                .account
                .active
                .iter()
                .filter(|&&(_, asset)| self.positions()[asset].stale)
                .count(),
        }
    }

    fn available(&self) -> f64 {
        match self.account.kind {
            AccountKind::Cash => self.account.cash,
            AccountKind::LinearPerpetual => {
                let (equity, _, _, margin, _) = self.account.totals(&self.data.0.assets);
                equity - margin
            }
        }
    }

    fn reserved(&self, exclude: Option<u64>) -> f64 {
        if self.account.kind == AccountKind::Cash {
            return 0.0;
        }
        self.orders
            .values()
            .filter(|pending| {
                pending.active_frame.is_some()
                    && !pending.order.reduce_only
                    && Some(pending.order.id) != exclude
            })
            .map(|pending| {
                let order = pending.order;
                let position = self.positions()[order.asset];
                let price = match order.kind {
                    OrderKind::Market => position.mark,
                    OrderKind::Limit(price) | OrderKind::Stop(price) => price,
                };
                self.account
                    .required(&self.data.0.assets[order.asset], order.quantity, price)
            })
            .sum()
    }

    fn live_frame(&self) -> Result<usize, Error> {
        if self.ended || self.failure.is_some() {
            return Err(Error::State);
        }
        self.frame.ok_or(Error::State)
    }

    pub fn submit(&mut self, order: Order) -> Result<(), Error> {
        let frame = self.live_frame()?;
        let timestamp = self.timestamp().unwrap();
        let asset = self.data.0.assets.get(order.asset).ok_or(Error::Order)?;
        if self.terminated[order.asset]
            || self.order_status.contains_key(&order.id)
            || !order.quantity.is_finite()
            || order.quantity == 0.0
            || !on_step(order.quantity, asset.quantity_step)
            || order.expires_at.is_some_and(|end| end <= timestamp)
            || matches!(order.kind, OrderKind::Limit(p) | OrderKind::Stop(p) if !positive(p) || !on_step(p, asset.price_step))
            || order.parent.is_some_and(|parent| {
                !order.reduce_only
                    || self.orders.get(&parent).is_none_or(|entry| {
                        entry.order.asset != order.asset
                            || entry.order.reduce_only
                            || entry.order.quantity.signum() == order.quantity.signum()
                    })
            })
        {
            return Err(Error::Order);
        }
        self.orders.insert(
            order.id,
            Pending {
                order,
                active_frame: order.parent.is_none().then_some(frame + 1),
            },
        );
        self.asset_orders[order.asset].insert(order.id);
        self.log_order(order, EventKind::Submitted, timestamp);
        Ok(())
    }

    pub fn cancel(&mut self, id: u64) -> Result<(), Error> {
        self.live_frame()?;
        if !self.orders.contains_key(&id) {
            return Err(Error::Order);
        }
        self.retire(id, EventKind::Cancelled, self.timestamp().unwrap());
        Ok(())
    }

    pub fn rebalance(&mut self, target: Target<'_>) -> Result<(), Error> {
        self.live_frame()?;
        let (values, weight) = match target {
            Target::Quantity(values) => (values, false),
            Target::Weight(values) => (values, true),
        };
        if values.len() != self.num_assets() {
            return Err(Error::Order);
        }
        let equity = self.account.totals(&self.data.0.assets).0;
        let mut quantities = Vec::with_capacity(values.len());
        for (i, &value) in values.iter().enumerate() {
            let position = self.positions()[i];
            let asset = &self.data.0.assets[i];
            if !value.is_finite()
                || (self.account.kind == AccountKind::Cash && value < 0.0)
                || (self.terminated[i] && value != 0.0)
                || (weight && value != 0.0 && (position.mark == 0.0 || position.stale))
            {
                return Err(Error::Order);
            }
            let quantity = if !weight || value == 0.0 {
                value
            } else {
                (equity / position.mark / asset.multiplier) * value
            };
            let rounded = round_qty(quantity, asset.quantity_step);
            if !rounded.is_finite() {
                return Err(Error::Order);
            }
            quantities.push(rounded);
        }
        self.target = Some(quantities);
        Ok(())
    }

    /// Returns true for a completed frame and false at EOF.
    pub fn next_frame(&mut self) -> Result<bool, Error> {
        if let Some(error) = self.failure {
            return Err(error);
        }
        if self.ended {
            return Ok(false);
        }
        let result = self.advance();
        if let Err(error) = result {
            self.failure = Some(error);
        }
        result
    }

    fn advance(&mut self) -> Result<bool, Error> {
        let data = Arc::clone(&self.data);
        let frame = self.frame.map_or(0, |frame| frame + 1);
        let Some(&close_time) = data.0.timestamps.get(frame) else {
            let timestamp = self.timestamp().unwrap_or_default();
            if let Some(target) = self.target.take() {
                for (i, quantity) in target.into_iter().enumerate() {
                    let remainder = quantity - self.positions()[i].quantity;
                    self.target_miss(timestamp, i, remainder);
                }
            }
            for id in self.orders.keys().copied().collect::<Vec<_>>() {
                self.retire(id, EventKind::Cancelled, timestamp);
            }
            self.ended = true;
            return Ok(false);
        };
        let n = data.num_assets();
        let mut target = self.target.take();
        let mut opening = Vec::new();
        if frame > 0 {
            for &i in &data.1 {
                let row = frame * n + i;
                if data.0.valid[row] != 0 {
                    opening.push((data.open_time(row), data.0.assets[i].id, i));
                }
            }
            if !opening.is_sorted() {
                opening.sort_unstable();
            }
            let mut start = 0;
            while start < opening.len() {
                let time = opening[start].0;
                let end = start + opening[start..].partition_point(|entry| entry.0 == time);
                self.apply_events(time)?;
                self.expire(time, false);
                for &(_, _, asset) in &opening[start..end] {
                    if self.terminated[asset] {
                        continue;
                    }
                    let position = &mut self.account.positions[asset];
                    position.mark = data.0.open[frame * n + asset];
                    position.stale = false;
                }
                let assets: Vec<_> = opening[start..end]
                    .iter()
                    .map(|entry| entry.2)
                    .filter(|&i| data.0.tradable[frame * n + i] != 0 && !self.terminated[i])
                    .collect();
                let liquidation = self.check_liquidation(time, &assets);
                if liquidation == Err(Error::Insolvent) {
                    self.record_snapshot(time);
                }
                if liquidation? {
                    if let Some(cancelled) = target.take() {
                        for (asset, qty) in cancelled.into_iter().enumerate() {
                            self.target_miss(time, asset, qty - self.positions()[asset].quantity);
                        }
                    }
                }
                for &asset in &assets {
                    self.match_orders(asset, frame, time, true)?;
                }
                if let Some(target) = &target {
                    self.execute_target(target, &assets, time)?;
                }
                start = end;
            }
        }
        // Intrabar touches are modeled at the close, after timestamped funding and
        // settlement, since OHLC gives no time for a touch.
        self.apply_events(close_time)?;
        if let Some(target) = target {
            for &asset in &data.1 {
                let row = frame * n + asset;
                // An asset settled after its opening may already have executed
                // its target. Only record misses for assets unable to open.
                if data.0.tradable[row] == 0 {
                    self.target_miss(
                        close_time,
                        asset,
                        target[asset] - self.positions()[asset].quantity,
                    );
                }
            }
        }
        self.expire(close_time, false);
        let mut tradable = Vec::new();
        for &asset in &data.1 {
            let row = frame * n + asset;
            if data.0.tradable[row] != 0 && !self.terminated[asset] {
                tradable.push(asset);
            }
        }
        // Match every asset against the same pre-close marks. Simultaneous
        // intrabar fills compete for collateral in stable asset-ID order.
        if frame > 0 {
            for &asset in &tradable {
                self.match_orders(asset, frame, close_time, false)?;
            }
        }
        for asset in 0..n {
            let row = frame * n + asset;
            if self.terminated[asset] {
                continue;
            }
            let position = &mut self.account.positions[asset];
            position.stale = data.0.valid[row] == 0;
            if !position.stale {
                position.mark = data
                    .0
                    .mark
                    .as_ref()
                    .map_or(data.0.close[row], |mark| mark[row]);
            }
        }
        self.expire(close_time, true);
        self.frame = Some(frame);
        let liquidation = self.check_liquidation(close_time, &tradable);
        if liquidation.is_ok() || liquidation == Err(Error::Insolvent) {
            self.record_snapshot(close_time);
        }
        liquidation?;
        Ok(true)
    }

    fn record_snapshot(&mut self, time: i64) {
        self.snapshots.push(self.snapshot_at(time));
        if self.level == RecordLevel::Full {
            self.position_history.push(self.positions().to_vec());
        }
    }

    fn apply_events(&mut self, until: i64) -> Result<(), Error> {
        let data = Arc::clone(&self.data);
        loop {
            let funding = data
                .0
                .funding
                .get(self.funding)
                .filter(|event| event.timestamp <= until);
            let settlement = data
                .0
                .settlements
                .get(self.settlement)
                .filter(|event| event.timestamp <= until);
            if let Some(event) = funding
                .filter(|event| settlement.is_none_or(|end| event.timestamp <= end.timestamp))
            {
                let quantity = self.positions()[event.asset].quantity;
                let amount =
                    -quantity * event.mark * data.0.assets[event.asset].multiplier * event.rate;
                let cash = self.account.cash + amount;
                if !amount.is_finite() || !cash.is_finite() {
                    return Err(Error::Data);
                }
                self.account.cash = cash;
                self.funding += 1;
                self.funding_cash_flow += amount;
                let frame = data
                    .0
                    .timestamps
                    .partition_point(|&close| close < event.timestamp);
                let row = frame * data.num_assets() + event.asset;
                if data.0.tradable[row] != 0
                    && data.open_time(row) < event.timestamp
                    && event.timestamp < data.0.timestamps[frame]
                {
                    self.intrabar_funding_approximation = true;
                }
                self.record(Event {
                    timestamp: event.timestamp,
                    asset: event.asset,
                    order: None,
                    kind: EventKind::Funding,
                    quantity,
                    price: event.mark,
                    amount,
                });
            } else if let Some(event) = settlement {
                let ids: Vec<_> = self
                    .orders
                    .values()
                    .filter(|p| p.order.asset == event.asset)
                    .map(|p| p.order.id)
                    .collect();
                for id in ids {
                    self.retire(id, EventKind::Cancelled, event.timestamp);
                }
                let quantity = -self.positions()[event.asset].quantity;
                if let Some(price) = event.price {
                    if quantity != 0.0 {
                        self.apply_fill(
                            event.asset,
                            quantity,
                            price,
                            event.timestamp,
                            None,
                            EventKind::Settlement,
                            0.0,
                        )?;
                    }
                    self.account.positions[event.asset].mark = price;
                    self.account.positions[event.asset].stale = false;
                } else {
                    self.incomplete = true;
                    self.account.positions[event.asset].stale = true;
                    self.record(Event {
                        timestamp: event.timestamp,
                        asset: event.asset,
                        order: None,
                        kind: EventKind::UnpricedDelisting,
                        quantity: -quantity,
                        price: self.positions()[event.asset].mark,
                        amount: 0.0,
                    });
                }
                self.terminated[event.asset] = true;
                self.settlement += 1;
            } else {
                break;
            }
        }
        Ok(())
    }

    fn expire(&mut self, time: i64, inclusive: bool) {
        let expired: Vec<_> = self
            .orders
            .values()
            .filter(|pending| {
                pending
                    .order
                    .expires_at
                    .is_some_and(|end| end < time || (inclusive && end == time))
            })
            .map(|pending| pending.order.id)
            .collect();
        for id in expired {
            self.retire(id, EventKind::Expired, time);
        }
    }

    fn match_orders(
        &mut self,
        asset: usize,
        frame: usize,
        time: i64,
        at_open: bool,
    ) -> Result<(), Error> {
        let row = frame * self.num_assets() + asset;
        let open = self.data.0.open[row];
        let high = if at_open { open } else { self.data.0.high[row] };
        let low = if at_open { open } else { self.data.0.low[row] };
        loop {
            let candidate = self.asset_orders[asset]
                .iter()
                .map(|id| &self.orders[id])
                .filter(|p| p.active_frame.is_some_and(|start| start <= frame))
                .filter_map(|p| {
                    p.order
                        .price(open, high, low, at_open)
                        .map(|price| (p.order, price))
                })
                .min_by_key(|(order, _)| (order.priority(), order.id));
            let Some((order, price)) = candidate else {
                return Ok(());
            };
            let current = self.positions()[asset].quantity;
            let fitting = if order.reduce_only {
                close_part(current, order.quantity)
            } else {
                order.quantity
            };
            let config = &self.data.0.assets[asset];
            let opening = fitting - close_part(current, fitting);
            let cost = self.account.required(config, opening, price);
            let release = if self.account.kind == AccountKind::LinearPerpetual {
                (fitting - opening).abs() * self.positions()[asset].mark * config.multiplier
                    / config.leverage
            } else {
                0.0
            };
            if fitting == 0.0
                || (opening != 0.0
                    && fitting.abs() * price * config.multiplier < config.min_notional)
                || (opening != 0.0
                    && cost
                        > (self.available() - self.reserved(Some(order.id)) + release).max(0.0)
                            * (1.0 + 1e-12))
            {
                self.retire(order.id, EventKind::Rejected, time);
                continue;
            }
            match self.apply_fill(
                asset,
                fitting,
                price,
                time,
                Some(order.id),
                EventKind::Filled,
                config.fee_rate,
            ) {
                Ok(()) => {}
                Err(Error::Funds) => {
                    self.retire(order.id, EventKind::Rejected, time);
                    continue;
                }
                Err(error) => return Err(error),
            }
            self.orders.remove(&order.id);
            self.asset_orders[asset].remove(&order.id);
            self.order_status.insert(order.id, EventKind::Filled);
            let siblings: Vec<_> = self
                .orders
                .values()
                .filter(|p| {
                    p.order.asset == asset
                        && order.oco_group.is_some()
                        && p.order.oco_group == order.oco_group
                })
                .map(|p| p.order.id)
                .collect();
            for id in siblings {
                self.retire(id, EventKind::Cancelled, time);
            }
            for child in self
                .orders
                .values_mut()
                .filter(|p| p.order.parent == Some(order.id))
            {
                child.active_frame = Some(frame + usize::from(!at_open));
                child.order.quantity =
                    child.order.quantity.signum() * child.order.quantity.abs().min(fitting.abs());
            }
        }
    }

    fn execute_target(&mut self, target: &[f64], assets: &[usize], time: i64) -> Result<(), Error> {
        let data = Arc::clone(&self.data);
        for &i in assets {
            let p = self.positions()[i];
            let qty = close_part(p.quantity, target[i] - p.quantity);
            let asset = &data.0.assets[i];
            if qty != 0.0
                && (qty.abs() == p.quantity.abs()
                    || qty.abs() * p.mark * asset.multiplier >= asset.min_notional)
            {
                self.apply_fill(
                    i,
                    qty,
                    p.mark,
                    time,
                    None,
                    EventKind::Filled,
                    asset.fee_rate,
                )?;
            }
        }
        let mut increases = Vec::with_capacity(assets.len());
        let mut required = 0.0;
        for &i in assets {
            let p = self.positions()[i];
            let asset = &data.0.assets[i];
            let delta = target[i] - p.quantity;
            let increase = round_qty(delta - close_part(p.quantity, delta), asset.quantity_step);
            if increase != 0.0 && increase.abs() * p.mark * asset.multiplier >= asset.min_notional {
                required += self.account.required(asset, increase, p.mark);
                increases.push((i, increase));
            }
        }
        let available = (self.available() - self.reserved(None)).max(0.0);
        let scale = if required > available {
            available / required
        } else {
            1.0
        };
        for (i, increase) in increases {
            let p = self.positions()[i];
            let asset = &data.0.assets[i];
            let qty = round_qty(increase * scale, asset.quantity_step);
            if qty != 0.0 && qty.abs() * p.mark * asset.multiplier >= asset.min_notional {
                self.apply_fill(
                    i,
                    qty,
                    p.mark,
                    time,
                    None,
                    EventKind::Filled,
                    asset.fee_rate,
                )?;
            }
        }
        for &i in assets {
            self.target_miss(time, i, target[i] - self.positions()[i].quantity);
        }
        Ok(())
    }

    fn check_liquidation(&mut self, time: i64, assets: &[usize]) -> Result<bool, Error> {
        let data = Arc::clone(&self.data);
        let (equity, _, _, _, maintenance) = self.account.totals(&data.0.assets);
        if !equity.is_finite() {
            return Err(Error::Data);
        }
        let breached = self.liquidation_enabled() && equity <= maintenance;
        if breached {
            for id in self.orders.keys().copied().collect::<Vec<_>>() {
                self.retire(id, EventKind::Cancelled, time);
            }
            for &i in assets {
                let position = self.positions()[i];
                if position.quantity != 0.0 {
                    self.apply_fill(
                        i,
                        -position.quantity,
                        position.mark,
                        time,
                        None,
                        EventKind::Liquidation,
                        self.liquidation_fee.unwrap() + data.0.assets[i].fee_rate,
                    )?;
                }
            }
        }
        if self.account.totals(&data.0.assets).0 <= 0.0 {
            return Err(Error::Insolvent);
        }
        Ok(breached)
    }

    #[allow(clippy::too_many_arguments)]
    fn apply_fill(
        &mut self,
        asset: usize,
        quantity: f64,
        price: f64,
        timestamp: i64,
        order: Option<u64>,
        kind: EventKind,
        fee: f64,
    ) -> Result<(), Error> {
        let amount = self
            .account
            .fill(asset, &self.data.0.assets[asset], quantity, price, fee)?;
        self.fees += amount;
        self.traded_notional += quantity.abs() * price * self.data.0.assets[asset].multiplier;
        self.record(Event {
            timestamp,
            asset,
            order,
            kind,
            quantity,
            price,
            amount,
        });
        Ok(())
    }

    fn log_order(&mut self, order: Order, kind: EventKind, timestamp: i64) {
        self.order_status.insert(order.id, kind);
        self.record(Event {
            timestamp,
            asset: order.asset,
            order: Some(order.id),
            kind,
            quantity: order.quantity,
            price: 0.0,
            amount: 0.0,
        });
    }

    fn retire(&mut self, id: u64, kind: EventKind, timestamp: i64) {
        if let Some(pending) = self.orders.remove(&id) {
            self.asset_orders[pending.order.asset].remove(&id);
            self.log_order(pending.order, kind, timestamp);
            let children: Vec<_> = self
                .orders
                .values()
                .filter(|child| child.order.parent == Some(id))
                .map(|child| child.order.id)
                .collect();
            for child in children {
                self.retire(child, EventKind::Cancelled, timestamp);
            }
        }
    }

    fn target_miss(&mut self, timestamp: i64, asset: usize, qty: f64) {
        if qty.abs() >= self.data.0.assets[asset].quantity_step * 0.5 {
            self.record(Event {
                timestamp,
                asset,
                order: None,
                kind: EventKind::TargetMiss,
                quantity: qty,
                price: 0.0,
                amount: 0.0,
            });
        }
    }

    fn record(&mut self, event: Event) {
        if self.level == RecordLevel::Full
            || (self.level == RecordLevel::Standard
                && !matches!(
                    event.kind,
                    EventKind::Submitted
                        | EventKind::Cancelled
                        | EventKind::Expired
                        | EventKind::Rejected
                ))
        {
            self.events.push(event);
        }
    }
}

fn close_part(current: f64, quantity: f64) -> f64 {
    if current * quantity < 0.0 {
        quantity.signum() * current.abs().min(quantity.abs())
    } else {
        0.0
    }
}

fn round_qty(quantity: f64, step: f64) -> f64 {
    let units = quantity / step;
    let nearest = units.round();
    let tolerance = (units.abs() * f64::EPSILON * 4.0).min(1e-8);
    if (units - nearest).abs() <= tolerance {
        nearest * step
    } else {
        units.trunc() * step
    }
}

fn on_step(value: f64, step: f64) -> bool {
    (value - round_qty(value, step)).abs() <= value.abs() * 1e-12
}
