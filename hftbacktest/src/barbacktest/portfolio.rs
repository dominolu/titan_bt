use std::collections::BTreeSet;

use super::{Asset, Error, data::positive};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AccountKind {
    Cash,
    LinearPerpetual,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct Position {
    pub quantity: f64,
    pub average_price: f64,
    pub realized_pnl: f64,
    pub mark: f64,
    pub stale: bool,
}

pub struct Account {
    pub kind: AccountKind,
    pub cash: f64,
    pub positions: Vec<Position>,
    pub(super) active: BTreeSet<(u64, usize)>,
}

impl Account {
    pub(super) fn new(kind: AccountKind, cash: f64, n: usize) -> Result<Self, Error> {
        if !positive(cash) {
            return Err(Error::Configuration);
        }
        Ok(Self {
            kind,
            cash,
            positions: vec![Position::default(); n],
            active: BTreeSet::new(),
        })
    }

    pub(super) fn totals(&self, assets: &[Asset]) -> (f64, f64, f64, f64, f64) {
        let (mut equity, mut gross, mut net, mut margin, mut maintenance) =
            (self.cash, 0.0, 0.0, 0.0, 0.0);
        for &(_, index) in &self.active {
            let (position, asset) = (self.positions[index], &assets[index]);
            let exposure = position.quantity * position.mark * asset.multiplier;
            gross += exposure.abs();
            net += exposure;
            match self.kind {
                AccountKind::Cash => equity += exposure,
                AccountKind::LinearPerpetual => {
                    equity += position.quantity
                        * (position.mark - position.average_price)
                        * asset.multiplier;
                    margin += exposure.abs() / asset.leverage;
                    maintenance += exposure.abs() * asset.maintenance_rate;
                }
            }
        }
        (equity, gross, net, margin, maintenance)
    }

    pub(super) fn fill(
        &mut self,
        index: usize,
        asset: &Asset,
        qty: f64,
        price: f64,
        fee_rate: f64,
    ) -> Result<f64, Error> {
        let position = &mut self.positions[index];
        let old = position.quantity;
        let mut new = old + qty;
        if new.abs() <= f64::EPSILON * old.abs().max(qty.abs()) * 4.0 {
            new = 0.0;
        }
        if self.kind == AccountKind::Cash && new < 0.0 {
            return Err(Error::Funds);
        }
        let closing = if old * qty < 0.0 {
            old.abs().min(qty.abs())
        } else {
            0.0
        };
        let realized = closing * old.signum() * (price - position.average_price) * asset.multiplier;
        let fee = qty.abs() * price * asset.multiplier * fee_rate;
        let cash = self.cash - fee
            + match self.kind {
                AccountKind::Cash => -qty * price * asset.multiplier,
                AccountKind::LinearPerpetual => realized,
            };
        let average = if new == 0.0 {
            0.0
        } else if old == 0.0 || old.signum() != new.signum() {
            price
        } else if old.signum() == qty.signum() {
            position.average_price + (price - position.average_price) * (qty / new)
        } else {
            position.average_price
        };
        if ![new, cash, realized + position.realized_pnl, average, fee]
            .into_iter()
            .all(f64::is_finite)
        {
            return Err(Error::Data);
        }
        if self.kind == AccountKind::Cash && qty > 0.0 && cash < -self.cash.abs() * 1e-12 {
            return Err(Error::Funds);
        }
        if old == 0.0 && new != 0.0 {
            self.active.insert((asset.id, index));
        } else if new == 0.0 && old != 0.0 {
            self.active.remove(&(asset.id, index));
        }
        self.cash = cash;
        position.quantity = new;
        position.average_price = average;
        position.realized_pnl += realized;
        Ok(fee)
    }

    pub(super) fn required(&self, asset: &Asset, qty: f64, price: f64) -> f64 {
        let notional = qty.abs() * price * asset.multiplier;
        notional
            * (asset.fee_rate
                + match self.kind {
                    AccountKind::Cash => 1.0,
                    AccountKind::LinearPerpetual => asset.leverage.recip(),
                })
    }
}
