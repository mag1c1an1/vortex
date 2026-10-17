// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! A byte budget for the decoded output of scans.
//!
//! A scan spawns its split tasks ahead of the consumer. Without a budget the only bound on that
//! lookahead is the task count (`concurrency × available_parallelism` per scan), and every
//! completed split stays decoded in the scan's queue until the consumer takes it. With a
//! [`ScanMemoryBudget`] installed on the session (see [`ScanMemorySessionExt`]), a scan admits a
//! split only once the split's estimated decoded size fits in the budget. The reservation is held
//! by a [`ScanMemoryPermit`] from before the split starts reading until its output is released:
//! at hand-off by default, or when the output itself is dropped if the scan attaches the permit
//! to it (`ScanBuilder::with_memory_retention`).
//!
//! A consumer that stops pulling therefore stops new decodes, and with them the segment reads
//! that only polled split tasks issue. Every scan may always have one split in flight, even
//! over budget, so a consumer that holds part of the budget can never stall its own input.

use std::any::Any;
use std::collections::VecDeque;
use std::fmt;
use std::pin::Pin;
use std::sync::Arc;
use std::task::Context;
use std::task::Poll;
use std::task::Waker;
use std::task::ready;

use futures::FutureExt;
use futures::Stream;
use futures::StreamExt;
use futures::future::BoxFuture;
use futures::stream::BoxStream;
use futures::stream::FuturesOrdered;
use futures::stream::FuturesUnordered;
use parking_lot::Mutex;
use parking_lot::MutexGuard;
use vortex_array::dtype::DType;
use vortex_error::VortexResult;
use vortex_io::runtime::Handle;
use vortex_io::runtime::Task;
use vortex_session::SessionExt;
use vortex_session::SessionVar;
use vortex_session::VortexSession;

/// Assumed decoded bytes per row of a variable-width value (string, binary, list), whose size
/// is unknown before decode.
const VARIABLE_WIDTH_ROW_BYTES: usize = 32;

/// A shared byte budget for the decoded output of scans.
pub struct ScanMemoryBudget {
    limit: usize,
    state: Mutex<BudgetState>,
}

#[derive(Default)]
struct BudgetState {
    reserved: usize,
    waiters: Vec<Waker>,
}

// SAFETY (unwind): every critical section is a few counter updates and a waiter list swap
// that cannot panic part-way, so no state is left half-updated across an unwind. Needed
// because buffers that own a permit must be `RefUnwindSafe` (arrow's `Allocation`).
impl std::panic::RefUnwindSafe for ScanMemoryBudget {}

impl ScanMemoryBudget {
    /// A budget of `limit` bytes.
    pub fn new(limit: usize) -> Arc<Self> {
        Arc::new(Self {
            limit,
            state: Mutex::new(BudgetState::default()),
        })
    }

    /// The configured limit in bytes.
    pub fn limit(&self) -> usize {
        self.limit
    }

    /// The bytes currently reserved. May exceed [`limit`](Self::limit) by the splits admitted
    /// unconditionally to keep scans progressing, and by permits re-sized to their output.
    pub fn reserved(&self) -> usize {
        self.lock().reserved
    }

    fn lock(&self) -> MutexGuard<'_, BudgetState> {
        self.state.lock()
    }

    /// Reserves `bytes` if they fit in the budget now.
    pub fn try_reserve(self: &Arc<Self>, bytes: usize) -> Option<ScanMemoryPermit> {
        let mut state = self.lock();
        if state.reserved.saturating_add(bytes) > self.limit {
            return None;
        }
        state.reserved += bytes;
        drop(state);
        Some(ScanMemoryPermit {
            budget: Arc::clone(self),
            bytes,
        })
    }

    /// Reserves `bytes` if they fit, or registers `cx` to be woken on the next release.
    ///
    /// A request larger than the whole budget is clamped to it: it waits for an idle budget
    /// rather than forever.
    fn poll_reserve(
        self: &Arc<Self>,
        bytes: usize,
        cx: &mut Context<'_>,
    ) -> Poll<ScanMemoryPermit> {
        let bytes = bytes.min(self.limit);
        let mut state = self.lock();
        if state.reserved.saturating_add(bytes) <= self.limit {
            state.reserved += bytes;
            drop(state);
            return Poll::Ready(ScanMemoryPermit {
                budget: Arc::clone(self),
                bytes,
            });
        }
        if !state
            .waiters
            .iter()
            .any(|waiter| waiter.will_wake(cx.waker()))
        {
            state.waiters.push(cx.waker().clone());
        }
        Poll::Pending
    }

    /// Reserves `bytes` regardless of the limit.
    fn reserve_unchecked(self: &Arc<Self>, bytes: usize) -> ScanMemoryPermit {
        self.grow(bytes);
        ScanMemoryPermit {
            budget: Arc::clone(self),
            bytes,
        }
    }

    fn grow(&self, bytes: usize) {
        let mut state = self.lock();
        state.reserved = state.reserved.saturating_add(bytes);
    }

    fn release(&self, bytes: usize) {
        if bytes == 0 {
            return;
        }
        let waiters = {
            let mut state = self.lock();
            state.reserved = state.reserved.saturating_sub(bytes);
            std::mem::take(&mut state.waiters)
        };
        waiters.into_iter().for_each(Waker::wake);
    }
}

impl fmt::Debug for ScanMemoryBudget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ScanMemoryBudget")
            .field("limit", &self.limit)
            .field("reserved", &self.reserved())
            .finish()
    }
}

/// Bytes of a [`ScanMemoryBudget`] held for one split's decoded output; released on drop.
pub struct ScanMemoryPermit {
    budget: Arc<ScanMemoryBudget>,
    bytes: usize,
}

impl ScanMemoryPermit {
    /// The bytes this permit holds.
    pub fn bytes(&self) -> usize {
        self.bytes
    }

    /// Re-sizes the reservation to the measured size of the output it covers.
    ///
    /// Growing never waits, since the output already exists; it only delays later admissions.
    /// Shrinking returns the difference to the budget.
    pub fn resize(&mut self, bytes: usize) {
        if bytes > self.bytes {
            self.budget.grow(bytes - self.bytes);
        } else {
            self.budget.release(self.bytes - bytes);
        }
        self.bytes = bytes;
    }
}

impl Drop for ScanMemoryPermit {
    fn drop(&mut self) {
        self.budget.release(self.bytes);
    }
}

impl fmt::Debug for ScanMemoryPermit {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ScanMemoryPermit")
            .field("bytes", &self.bytes)
            .finish()
    }
}

/// Session state carrying the scan memory budget; scans are unbudgeted by default.
#[derive(Clone, Debug, Default)]
pub struct ScanMemorySession {
    budget: Option<Arc<ScanMemoryBudget>>,
}

impl SessionVar for ScanMemorySession {
    fn as_any(&self) -> &dyn Any {
        self
    }

    fn as_any_mut(&mut self) -> &mut dyn Any {
        self
    }
}

/// Extension methods for the scan memory budget of a session.
pub trait ScanMemorySessionExt: SessionExt {
    /// The budget every scan of this session reserves its decoded output from, if any.
    fn scan_memory_budget(&self) -> Option<Arc<ScanMemoryBudget>> {
        self.get::<ScanMemorySession>().budget.clone()
    }

    /// Makes every scan of this session reserve its decoded output from `budget`.
    fn with_scan_memory_budget(self, budget: Arc<ScanMemoryBudget>) -> VortexSession {
        let session = self.session();
        session.get_mut::<ScanMemorySession>().budget = Some(budget);
        session
    }
}

impl<S: SessionExt> ScanMemorySessionExt for S {}

/// Attaches a split's permit to its output, so the reservation lasts as long as the output.
pub type RetainFn<A> = Arc<dyn Fn(A, ScanMemoryPermit) -> VortexResult<A> + Send + Sync>;

/// One split task with the number of rows it may produce.
pub(crate) struct SizedTask<A> {
    pub(crate) future: BoxFuture<'static, VortexResult<Option<A>>>,
    pub(crate) rows: u64,
}

/// Estimated decoded bytes per row of `dtype`.
pub(crate) fn decoded_row_bytes(dtype: &DType) -> usize {
    match dtype {
        DType::Struct(fields, _) => fields.fields().map(|field| decoded_row_bytes(&field)).sum(),
        DType::Extension(ext) => decoded_row_bytes(ext.storage_dtype()),
        other => other.element_size().unwrap_or(VARIABLE_WIDTH_ROW_BYTES),
    }
}

/// Runs `tasks` on `handle`, at most `concurrency` at a time and, with a `budget`, only as many
/// as their estimated output fits in it.
pub(crate) fn spawn_scan_tasks<A: 'static + Send>(
    tasks: Vec<SizedTask<A>>,
    handle: Handle,
    ordered: bool,
    concurrency: usize,
    budget: Option<Arc<ScanMemoryBudget>>,
    row_bytes: usize,
    retain: Option<RetainFn<A>>,
) -> BoxStream<'static, VortexResult<A>> {
    let Some(budget) = budget else {
        let stream = futures::stream::iter(tasks).map(move |task| handle.spawn(task.future));
        let stream = if ordered {
            stream.buffered(concurrency).boxed()
        } else {
            stream.buffer_unordered(concurrency).boxed()
        };
        return stream
            .filter_map(|chunk| async move { chunk.transpose() })
            .boxed();
    };
    BudgetedScan {
        pending: tasks.into(),
        in_flight: if ordered {
            InFlight::Ordered(FuturesOrdered::new())
        } else {
            InFlight::Unordered(FuturesUnordered::new())
        },
        handle,
        concurrency,
        budget,
        row_bytes,
        retain,
    }
    .boxed()
}

/// The output of a split task, with its permit unless the task attached it to the output.
type SplitOutput<A> = (VortexResult<Option<A>>, Option<ScanMemoryPermit>);

enum InFlight<T> {
    Ordered(FuturesOrdered<Task<T>>),
    Unordered(FuturesUnordered<Task<T>>),
}

impl<T> InFlight<T> {
    fn len(&self) -> usize {
        match self {
            Self::Ordered(tasks) => tasks.len(),
            Self::Unordered(tasks) => tasks.len(),
        }
    }

    fn push(&mut self, task: Task<T>) {
        match self {
            Self::Ordered(tasks) => tasks.push_back(task),
            Self::Unordered(tasks) => tasks.push(task),
        }
    }

    fn poll_next(&mut self, cx: &mut Context<'_>) -> Poll<Option<T>> {
        match self {
            Self::Ordered(tasks) => tasks.poll_next_unpin(cx),
            Self::Unordered(tasks) => tasks.poll_next_unpin(cx),
        }
    }
}

struct BudgetedScan<A: 'static + Send> {
    /// Splits not yet admitted, in scan order.
    pending: VecDeque<SizedTask<A>>,
    in_flight: InFlight<SplitOutput<A>>,
    handle: Handle,
    concurrency: usize,
    budget: Arc<ScanMemoryBudget>,
    row_bytes: usize,
    retain: Option<RetainFn<A>>,
}

impl<A: 'static + Send> BudgetedScan<A> {
    /// Admits pending splits, in order, while the task count and the budget allow.
    fn admit(&mut self, cx: &mut Context<'_>) {
        while self.in_flight.len() < self.concurrency {
            let Some(next) = self.pending.front() else {
                return;
            };
            let estimate = usize::try_from(next.rows)
                .unwrap_or(usize::MAX)
                .saturating_mul(self.row_bytes);
            let permit = if self.in_flight.len() == 0 {
                // The scan's only split: always admitted, so it progresses even while its
                // consumer holds the budget.
                self.budget.reserve_unchecked(estimate)
            } else {
                match self.budget.poll_reserve(estimate, cx) {
                    Poll::Ready(permit) => permit,
                    Poll::Pending => return,
                }
            };
            let Some(task) = self.pending.pop_front() else {
                return;
            };
            let retain = self.retain.clone();
            let split = async move {
                match task.future.await {
                    Ok(Some(output)) => match retain {
                        Some(retain) => (retain(output, permit).map(Some), None),
                        None => (Ok(Some(output)), Some(permit)),
                    },
                    other => (other, None),
                }
            };
            self.in_flight.push(self.handle.spawn(split.boxed()));
        }
    }
}

impl<A: 'static + Send> Unpin for BudgetedScan<A> {}

impl<A: 'static + Send> Stream for BudgetedScan<A> {
    type Item = VortexResult<A>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        loop {
            self.admit(cx);
            match ready!(self.in_flight.poll_next(cx)) {
                // Nothing in flight after `admit` means nothing is pending either.
                None => return Poll::Ready(None),
                // An unretained permit is released at hand-off.
                Some((Ok(Some(output)), _permit)) => return Poll::Ready(Some(Ok(output))),
                Some((Ok(None), _permit)) => continue,
                Some((Err(err), _permit)) => return Poll::Ready(Some(Err(err))),
            }
        }
    }
}
