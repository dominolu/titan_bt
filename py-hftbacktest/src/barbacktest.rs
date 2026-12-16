use std::{
    collections::HashMap,
    marker::PhantomData,
    mem::{align_of, size_of},
    panic::{AssertUnwindSafe, catch_unwind},
    slice,
    sync::{
        Arc, LazyLock, Mutex, RwLock,
        atomic::{AtomicU64, Ordering},
    },
};

use pyo3::{
    ffi::PyObject,
    prelude::*,
    types::{PyBytes, PyTuple},
};

use hftbacktest::barbacktest::{
    AccountKind, Asset, BarBacktest, BarData, BarInput, Column, Error, Funding, Order, OrderKind,
    RecordLevel, Target, TerminalEvent,
};

type Engine = Arc<Mutex<BarBacktest>>;
type Registry<T> = LazyLock<RwLock<HashMap<u64, T>>>;
static NEXT: AtomicU64 = AtomicU64::new(1);
static DATA: Registry<Arc<BarData>> = LazyLock::new(Default::default);
static ENGINES: Registry<Engine> = LazyLock::new(Default::default);

#[repr(C)]
#[derive(Clone, Copy)]
pub struct AssetInput {
    id: u64,
    multiplier: f64,
    quantity_step: f64,
    price_step: f64,
    min_notional: f64,
    fee_rate: f64,
    leverage: f64,
    maintenance_rate: f64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct EventInput {
    timestamp: i64,
    asset: u64,
    price: f64,
    rate: f64,
}

#[repr(C)]
pub struct DataInput {
    frames: u64,
    assets: u64,
    timestamps: *const i64,
    open_times: *const i64,
    open: *const f64,
    high: *const f64,
    low: *const f64,
    close: *const f64,
    volume: *const f64,
    valid: *const u8,
    tradable: *const u8,
    mark: *const f64,
    metadata: *const AssetInput,
    num_funding: u64,
    funding: *const EventInput,
    num_settlements: u64,
    settlements: *const EventInput,
}

fn entry(function: impl FnOnce() -> Result<i64, Error>) -> i64 {
    match catch_unwind(AssertUnwindSafe(function)) {
        Ok(Ok(value)) => value,
        Ok(Err(Error::Data)) => -1,
        Ok(Err(Error::Configuration)) => -2,
        Ok(Err(Error::State)) => -3,
        Ok(Err(Error::Order)) => -4,
        Ok(Err(Error::Funds)) => -5,
        Ok(Err(Error::Insolvent)) => -6,
        Err(_) => -7,
    }
}

fn read_registry<T: Clone>(registry: &Registry<T>, id: u64) -> Result<T, Error> {
    registry
        .read()
        .map_err(|_| Error::State)?
        .get(&id)
        .cloned()
        .ok_or(Error::State)
}

fn insert<T>(registry: &Registry<T>, value: T) -> Result<i64, Error> {
    let id = NEXT
        .fetch_update(Ordering::Relaxed, Ordering::Relaxed, |id| {
            (id < i64::MAX as u64).then_some(id + 1)
        })
        .map_err(|_| Error::State)?;
    registry
        .write()
        .map_err(|_| Error::State)?
        .insert(id, value);
    Ok(id as i64)
}

fn remove<T>(registry: &Registry<T>, id: u64) -> Result<i64, Error> {
    registry
        .write()
        .map_err(|_| Error::State)?
        .remove(&id)
        .ok_or(Error::State)?;
    Ok(0)
}

fn with_engine(handle: u64, function: impl FnOnce(&mut BarBacktest) -> Result<i64, Error>) -> i64 {
    entry(|| {
        let engine = read_registry(&ENGINES, handle)?;
        let mut engine = engine.lock().map_err(|_| Error::State)?;
        function(&mut engine)
    })
}

fn check_buffer<T>(ptr: *const T, length: usize) -> Result<(), Error> {
    if length != 0
        && (ptr.is_null()
            || (ptr as usize) % align_of::<T>() != 0
            || length > isize::MAX as usize / size_of::<T>())
    {
        return Err(Error::Data);
    }
    Ok(())
}

// The caller owns an initialized buffer of the given length for the call.
unsafe fn input_slice<'a, T>(ptr: *const T, length: usize) -> Result<&'a [T], Error> {
    check_buffer(ptr, length)?;
    if length == 0 {
        Ok(&[])
    } else {
        Ok(unsafe { slice::from_raw_parts(ptr, length) })
    }
}

struct BytesColumn<T> {
    owner: Py<PyBytes>,
    address: usize,
    length: usize,
    element: PhantomData<T>,
}

impl<T> AsRef<[T]> for BytesColumn<T> {
    fn as_ref(&self) -> &[T] {
        // The extent and alignment were checked against immutable PyBytes.
        let _owner = &self.owner;
        unsafe { slice::from_raw_parts(self.address as *const T, self.length) }
    }
}

// Used only for i64, f64, and u8, whose bit patterns are all valid.
unsafe fn column<T: Copy + Send + Sync + 'static>(
    ptr: *const T,
    length: usize,
    owners: Option<&Bound<'_, PyTuple>>,
    index: usize,
) -> Result<Column<T>, Error> {
    if let Some(owners) = owners {
        let item = owners.get_item(index).map_err(|_| Error::Data)?;
        if !item.is_none() && length != 0 {
            let owner = item.cast_into::<PyBytes>().map_err(|_| Error::Data)?;
            let bytes = owner.as_bytes();
            check_buffer(ptr, length)?;
            let offset = (ptr as usize)
                .checked_sub(bytes.as_ptr() as usize)
                .ok_or(Error::Data)?;
            if offset > bytes.len() || length > (bytes.len() - offset) / size_of::<T>() {
                return Err(Error::Data);
            }
            return Ok(Column::Shared(Arc::new(BytesColumn {
                owner: owner.unbind(),
                address: ptr as usize,
                length,
                element: PhantomData,
            })));
        }
    }
    Ok(Column::Owned(unsafe { input_slice(ptr, length)? }.to_vec()))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn titan_bar_data_create(desc: *const DataInput) -> i64 {
    entry(|| unsafe { create_data(desc, None, None) })
}

/// Called with PyDLL, which holds the GIL and keeps the owner tuple live.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn titan_bar_data_create_immutable(
    desc: *const DataInput,
    owners: *mut PyObject,
    open_times_length: u64,
) -> i64 {
    entry(|| {
        if owners.is_null() {
            return Err(Error::Data);
        }
        let py = unsafe { Python::assume_attached() };
        let owners = unsafe { Bound::<PyAny>::from_borrowed_ptr(py, owners) };
        unsafe {
            create_data(
                desc,
                Some(owners.cast::<PyTuple>().map_err(|_| Error::Data)?),
                Some(open_times_length),
            )
        }
    })
}

unsafe fn create_data(
    desc: *const DataInput,
    owners: Option<&Bound<'_, PyTuple>>,
    open_times_length: Option<u64>,
) -> Result<i64, Error> {
    let d = &unsafe { input_slice(desc, 1)? }[0];
    let rows = usize::try_from(d.frames).map_err(|_| Error::Data)?;
    let cols = usize::try_from(d.assets).map_err(|_| Error::Data)?;
    let length = rows.checked_mul(cols).ok_or(Error::Data)?;
    let assets = unsafe { input_slice(d.metadata, cols)? }
        .iter()
        .map(|asset| Asset {
            id: asset.id,
            multiplier: asset.multiplier,
            quantity_step: asset.quantity_step,
            price_step: asset.price_step,
            min_notional: asset.min_notional,
            fee_rate: asset.fee_rate,
            leverage: asset.leverage,
            maintenance_rate: asset.maintenance_rate,
        })
        .collect();
    let funding = unsafe {
        input_slice(
            d.funding,
            usize::try_from(d.num_funding).map_err(|_| Error::Data)?,
        )?
    }
    .iter()
    .map(|event| {
        Ok(Funding {
            timestamp: event.timestamp,
            asset: usize::try_from(event.asset).map_err(|_| Error::Data)?,
            mark: event.price,
            rate: event.rate,
        })
    })
    .collect::<Result<_, Error>>()?;
    let settlements = unsafe {
        input_slice(
            d.settlements,
            usize::try_from(d.num_settlements).map_err(|_| Error::Data)?,
        )?
    }
    .iter()
    .map(|event| {
        Ok(TerminalEvent {
            timestamp: event.timestamp,
            asset: usize::try_from(event.asset).map_err(|_| Error::Data)?,
            price: (owners.is_none() || event.rate == 0.0).then_some(event.price),
        })
    })
    .collect::<Result<_, Error>>()?;
    let data = unsafe {
        BarInput {
            timestamps: column(d.timestamps, rows, owners, 0)?,
            open_times: column(
                d.open_times,
                open_times_length
                    .map_or(Ok(length), usize::try_from)
                    .map_err(|_| Error::Data)?,
                owners,
                1,
            )?,
            open: column(d.open, length, owners, 2)?,
            high: column(d.high, length, owners, 3)?,
            low: column(d.low, length, owners, 4)?,
            close: column(d.close, length, owners, 5)?,
            volume: column(d.volume, length, owners, 6)?,
            valid: column(d.valid, length, owners, 7)?,
            tradable: column(d.tradable, length, owners, 8)?,
            mark: if d.mark.is_null() {
                None
            } else {
                Some(column(d.mark, length, owners, 9)?)
            },
            assets,
            funding,
            settlements,
        }
    };
    insert(&DATA, Arc::new(BarData::from_columns(data)?))
}

#[unsafe(no_mangle)]
pub extern "C" fn titan_bar_data_close(handle: u64) -> i64 {
    entry(|| remove(&DATA, handle))
}

#[unsafe(no_mangle)]
pub extern "C" fn titan_bar_create(
    data: u64,
    account: u8,
    cash: f64,
    level: u8,
    liquidation: u8,
    fee: f64,
) -> i64 {
    entry(|| {
        let account = match account {
            0 => AccountKind::Cash,
            1 => AccountKind::LinearPerpetual,
            _ => return Err(Error::Configuration),
        };
        let level = match level {
            0 => RecordLevel::Minimal,
            1 => RecordLevel::Standard,
            2 => RecordLevel::Full,
            _ => return Err(Error::Configuration),
        };
        let engine = BarBacktest::new(
            read_registry(&DATA, data)?,
            account,
            cash,
            level,
            (liquidation != 0).then_some(fee),
        )?;
        insert(&ENGINES, Arc::new(Mutex::new(engine)))
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn titan_bar_close(handle: u64) -> i64 {
    entry(|| remove(&ENGINES, handle))
}

#[unsafe(no_mangle)]
pub extern "C" fn titan_bar_next(handle: u64) -> i64 {
    with_engine(handle, |bt| Ok(i64::from(!bt.next_frame()?)))
}

#[unsafe(no_mangle)]
pub extern "C" fn titan_bar_index(handle: u64) -> i64 {
    with_engine(handle, |bt| Ok(bt.frame().ok_or(Error::State)? as i64))
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn titan_bar_time(handle: u64, output: *mut i64) -> i64 {
    with_engine(handle, |bt| {
        check_buffer(output, 1)?;
        unsafe { output.write(bt.timestamp().ok_or(Error::State)?) };
        Ok(0)
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn titan_bar_number(handle: u64, field: u8) -> f64 {
    let mut value = f64::NAN;
    with_engine(handle, |bt| {
        let snapshot = bt.snapshot();
        value = match field {
            0 => snapshot.equity,
            1 => snapshot.cash,
            2 => snapshot.available_margin,
            _ => return Err(Error::State),
        };
        Ok(0)
    });
    value
}

#[unsafe(no_mangle)]
pub extern "C" fn titan_bar_position(handle: u64, index: u64) -> f64 {
    let mut value = f64::NAN;
    with_engine(handle, |bt| {
        let index = usize::try_from(index).map_err(|_| Error::Order)?;
        value = bt.positions().get(index).ok_or(Error::Order)?.quantity;
        Ok(0)
    });
    value
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn titan_bar_positions(handle: u64, output: *mut f64, length: u64) -> i64 {
    with_engine(handle, |bt| {
        let n = bt.num_assets();
        if length != n as u64 {
            return Err(Error::Data);
        }
        check_buffer(output, n)?;
        for (i, position) in bt.positions().iter().enumerate() {
            unsafe { output.add(i).write(position.quantity) };
        }
        Ok(0)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn titan_bar_target(
    handle: u64,
    input: *const f64,
    length: u64,
    weight: u8,
) -> i64 {
    with_engine(handle, |bt| {
        if length != bt.num_assets() as u64 {
            return Err(Error::Order);
        }
        let values = unsafe { input_slice(input, bt.num_assets())? };
        bt.rebalance(if weight == 0 {
            Target::Quantity(values)
        } else {
            Target::Weight(values)
        })?;
        Ok(0)
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn titan_bar_order(
    handle: u64,
    id: u64,
    asset: u64,
    quantity: f64,
    kind: u8,
    price: f64,
    reduce: u8,
    expiry: i64,
    group: u64,
    parent: u64,
) -> i64 {
    with_engine(handle, |bt| {
        let kind = match kind {
            0 => OrderKind::Market,
            1 => OrderKind::Limit(price),
            2 => OrderKind::Stop(price),
            _ => return Err(Error::Order),
        };
        bt.submit(Order {
            id,
            asset: usize::try_from(asset).map_err(|_| Error::Order)?,
            quantity,
            kind,
            reduce_only: reduce != 0,
            expires_at: (expiry != i64::MIN).then_some(expiry),
            oco_group: (group != u64::MAX).then_some(group),
            parent: (parent != u64::MAX).then_some(parent),
        })?;
        Ok(0)
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn titan_bar_cancel(handle: u64, id: u64) -> i64 {
    with_engine(handle, |bt| {
        bt.cancel(id)?;
        Ok(0)
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn titan_bar_order_status(handle: u64, id: u64) -> i64 {
    with_engine(handle, |bt| {
        Ok(bt.order_status(id).ok_or(Error::Order)? as i64)
    })
}

#[repr(C)]
pub struct OrderStatusOutput {
    id: u64,
    status: u64,
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn titan_bar_orders(
    handle: u64,
    output: *mut OrderStatusOutput,
    length: u64,
) -> i64 {
    with_engine(handle, |bt| {
        let orders = bt.orders();
        if length != orders.len() as u64 {
            return Err(Error::Data);
        }
        check_buffer(output, orders.len())?;
        for (index, (id, kind)) in orders.enumerate() {
            unsafe {
                output.add(index).write(OrderStatusOutput {
                    id,
                    status: kind as u64,
                })
            };
        }
        Ok(0)
    })
}

#[repr(C)]
pub struct SnapshotOutput {
    timestamp: i64,
    cash: f64,
    equity: f64,
    gross_exposure: f64,
    net_exposure: f64,
    initial_margin: f64,
    available_margin: f64,
    stale_positions: u64,
    fees: f64,
    funding_cash_flow: f64,
}

#[repr(C)]
pub struct SnapshotExtendedOutput {
    account: SnapshotOutput,
    traded_notional: f64,
    liquidation_enabled: u64,
    intrabar_funding_approximation: u64,
    incomplete: u64,
}

#[repr(C)]
pub struct EventOutput {
    timestamp: i64,
    asset: u64,
    order: u64,
    kind: u64,
    quantity: f64,
    price: f64,
    amount: f64,
}

#[repr(C)]
pub struct PositionOutput {
    quantity: f64,
    average_price: f64,
    realized_pnl: f64,
    mark: f64,
    stale: u64,
}

#[unsafe(no_mangle)]
pub extern "C" fn titan_bar_record_len(handle: u64, kind: u8) -> i64 {
    with_engine(handle, |bt| match kind {
        0 => Ok(bt.snapshots.len() as i64),
        1 => Ok(bt.events.len() as i64),
        2 => Ok(bt.position_history.len() as i64),
        3 => Ok(bt.orders().len() as i64),
        _ => Err(Error::Data),
    })
}

impl From<&hftbacktest::barbacktest::Snapshot> for SnapshotOutput {
    fn from(row: &hftbacktest::barbacktest::Snapshot) -> Self {
        Self {
            timestamp: row.timestamp,
            cash: row.cash,
            equity: row.equity,
            gross_exposure: row.gross_exposure,
            net_exposure: row.net_exposure,
            initial_margin: row.initial_margin,
            available_margin: row.available_margin,
            stale_positions: row.stale_positions as u64,
            fees: row.fees,
            funding_cash_flow: row.funding_cash_flow,
        }
    }
}

unsafe fn copy_snapshots<T>(
    handle: u64,
    output: *mut T,
    length: u64,
    to_row: impl Fn(&hftbacktest::barbacktest::Snapshot) -> T,
) -> i64 {
    with_engine(handle, |bt| {
        if length != bt.snapshots.len() as u64 {
            return Err(Error::Data);
        }
        check_buffer(output, bt.snapshots.len())?;
        for (index, row) in bt.snapshots.iter().enumerate() {
            unsafe { output.add(index).write(to_row(row)) };
        }
        Ok(0)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn titan_bar_snapshots(
    handle: u64,
    output: *mut SnapshotOutput,
    length: u64,
) -> i64 {
    unsafe { copy_snapshots(handle, output, length, |row| row.into()) }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn titan_bar_snapshots_extended(
    handle: u64,
    output: *mut SnapshotExtendedOutput,
    length: u64,
) -> i64 {
    unsafe {
        copy_snapshots(handle, output, length, |row| SnapshotExtendedOutput {
            account: row.into(),
            traded_notional: row.traded_notional,
            liquidation_enabled: u64::from(row.liquidation_enabled),
            intrabar_funding_approximation: u64::from(row.intrabar_funding_approximation),
            incomplete: u64::from(row.incomplete),
        })
    }
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn titan_bar_events(
    handle: u64,
    output: *mut EventOutput,
    length: u64,
) -> i64 {
    with_engine(handle, |bt| {
        if length != bt.events.len() as u64 {
            return Err(Error::Data);
        }
        check_buffer(output, bt.events.len())?;
        for (i, event) in bt.events.iter().enumerate() {
            unsafe {
                output.add(i).write(EventOutput {
                    timestamp: event.timestamp,
                    asset: event.asset as u64,
                    order: event.order.unwrap_or(u64::MAX),
                    kind: event.kind as u64,
                    quantity: event.quantity,
                    price: event.price,
                    amount: event.amount,
                })
            };
        }
        Ok(0)
    })
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn titan_bar_position_history(
    handle: u64,
    output: *mut PositionOutput,
    frames: u64,
) -> i64 {
    with_engine(handle, |bt| {
        if frames != bt.position_history.len() as u64 {
            return Err(Error::Data);
        }
        let columns = bt.num_assets();
        let length = bt
            .position_history
            .len()
            .checked_mul(columns)
            .ok_or(Error::Data)?;
        check_buffer(output, length)?;
        for (i, position) in bt.position_history.iter().flatten().enumerate() {
            unsafe {
                output.add(i).write(PositionOutput {
                    quantity: position.quantity,
                    average_price: position.average_price,
                    realized_pnl: position.realized_pnl,
                    mark: position.mark,
                    stale: u64::from(position.stale),
                })
            };
        }
        Ok(0)
    })
}
