// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright the Vortex contributors

//! Ties a scan memory permit to the lifetime of a decoded [`RecordBatch`].

use std::ptr::NonNull;
use std::sync::Arc;

use datafusion_common::arrow::array::Array;
use datafusion_common::arrow::array::ArrayData;
use datafusion_common::arrow::array::RecordBatch;
use datafusion_common::arrow::array::RecordBatchOptions;
use datafusion_common::arrow::array::make_array;
use datafusion_common::arrow::buffer::BooleanBuffer;
use datafusion_common::arrow::buffer::Buffer;
use datafusion_common::arrow::buffer::NullBuffer;
use vortex::error::VortexResult;
use vortex::layout::scan::memory::ScanMemoryPermit;

/// Re-sizes `permit` to the batch's memory and makes every buffer of the batch co-own it.
///
/// The permit is released once the batch and everything derived from it without copying
/// (slices, projections, arrays taken from its columns) are dropped, so decoded data a
/// consumer retains keeps counting against the scan memory budget.
pub(crate) fn retain_batch(
    batch: RecordBatch,
    mut permit: ScanMemoryPermit,
) -> VortexResult<RecordBatch> {
    permit.resize(batch.get_array_memory_size());
    let owner = Arc::new(permit);
    let columns = batch
        .columns()
        .iter()
        .map(|column| make_array(retain_data(column.to_data(), &owner)))
        .collect();
    Ok(RecordBatch::try_new_with_options(
        batch.schema(),
        columns,
        &RecordBatchOptions::new().with_row_count(Some(batch.num_rows())),
    )?)
}

fn retain_data(data: ArrayData, owner: &Arc<ScanMemoryPermit>) -> ArrayData {
    let buffers = data
        .buffers()
        .iter()
        .map(|buffer| retain_buffer(buffer, owner))
        .collect();
    let children = data
        .child_data()
        .iter()
        .map(|child| retain_data(child.clone(), owner))
        .collect();
    let nulls = data.nulls().map(|nulls| {
        let values = BooleanBuffer::new(
            retain_buffer(nulls.buffer(), owner),
            nulls.offset(),
            nulls.len(),
        );
        // SAFETY: the same bits as `nulls`, so its null count still holds.
        unsafe { NullBuffer::new_unchecked(values, nulls.null_count()) }
    });
    let builder = data
        .into_builder()
        .buffers(buffers)
        .child_data(children)
        .nulls(nulls);
    // SAFETY: the buffers hold the same bytes at the same offsets as the valid `data`.
    unsafe { builder.build_unchecked() }
}

/// Keeps a buffer's original allocation, and the permit, alive for a re-wrapped buffer.
struct RetainedAllocation {
    _buffer: Buffer,
    _permit: Arc<ScanMemoryPermit>,
}

fn retain_buffer(buffer: &Buffer, owner: &Arc<ScanMemoryPermit>) -> Buffer {
    let ptr = NonNull::new(buffer.as_ptr().cast_mut()).unwrap_or(NonNull::dangling());
    let len = buffer.len();
    let allocation = Arc::new(RetainedAllocation {
        _buffer: buffer.clone(),
        _permit: Arc::clone(owner),
    });
    // SAFETY: `allocation` owns a clone of `buffer`, so `ptr..ptr + len` stays valid and
    // immutable for as long as the returned buffer exists.
    unsafe { Buffer::from_custom_allocation(ptr, len, allocation) }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use datafusion_common::arrow::array::Array;
    use datafusion_common::arrow::array::ArrayRef;
    use datafusion_common::arrow::array::Int64Array;
    use datafusion_common::arrow::array::RecordBatch;
    use datafusion_common::arrow::array::StringArray;
    use datafusion_common::arrow::array::StructArray;
    use datafusion_common::arrow::datatypes::DataType;
    use datafusion_common::arrow::datatypes::Field;
    use vortex::layout::scan::memory::ScanMemoryBudget;

    use super::retain_batch;

    #[test]
    fn a_retained_batch_holds_its_reservation_until_its_last_slice_is_dropped() {
        let ids: ArrayRef = Arc::new(Int64Array::from(vec![Some(1), None, Some(3)]));
        let names: ArrayRef = Arc::new(StringArray::from(vec!["a", "bb", "ccc"]));
        let nested: ArrayRef = Arc::new(StructArray::from(vec![(
            Arc::new(Field::new("n", DataType::Int64, true)),
            Arc::clone(&ids),
        )]));
        let batch =
            RecordBatch::try_from_iter([("id", ids), ("name", names), ("nested", nested)]).unwrap();
        let expected = batch.clone();

        let budget = ScanMemoryBudget::new(1 << 20);
        let permit = budget
            .try_reserve(1)
            .expect("an idle budget admits a reservation");
        let retained = retain_batch(batch, permit).unwrap();

        // Same values, and the reservation now reflects the batch's memory.
        assert_eq!(retained, expected);
        let reserved = budget.reserved();
        assert_eq!(reserved, expected.get_array_memory_size());

        let slice = retained.column(1).slice(1, 1);
        drop(retained);
        assert_eq!(budget.reserved(), reserved, "a live slice keeps the permit");
        assert_eq!(slice.len(), 1);
        drop(slice);
        assert_eq!(budget.reserved(), 0);
    }
}
