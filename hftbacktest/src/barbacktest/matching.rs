#[derive(Clone, Copy, Debug, PartialEq)]
pub enum OrderKind {
    Market,
    Limit(f64),
    Stop(f64),
}

#[derive(Clone, Copy, Debug)]
pub struct Order {
    pub id: u64,
    pub asset: usize,
    /// Positive buys, negative sells.
    pub quantity: f64,
    pub kind: OrderKind,
    pub reduce_only: bool,
    pub expires_at: Option<i64>,
    /// Orders in the same asset and group cancel each other upon execution.
    pub oco_group: Option<u64>,
    /// An attached order is activated when this entry order fills.
    pub parent: Option<u64>,
}

impl Order {
    pub(super) fn price(&self, open: f64, high: f64, low: f64, at_open: bool) -> Option<f64> {
        let buy = self.quantity > 0.0;
        match (self.kind, buy) {
            (OrderKind::Market, _) => at_open.then_some(open),
            (OrderKind::Limit(limit), true) if low <= limit => Some(open.min(limit)),
            (OrderKind::Limit(limit), false) if high >= limit => Some(open.max(limit)),
            (OrderKind::Stop(stop), true) if high >= stop => Some(open.max(stop)),
            (OrderKind::Stop(stop), false) if low <= stop => Some(open.min(stop)),
            _ => None,
        }
    }

    pub(super) fn priority(&self) -> u8 {
        match self.kind {
            OrderKind::Stop(_) if self.reduce_only => 0,
            _ => 1,
        }
    }
}
