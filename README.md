# arrow-select

Apache Arrow selection, gather (`take` / `take_nullable`), filtering (`filter` / `filter_batch`), conditional selection (`zip` / `if_then_else`), batch compaction (`compact`), and concatenation (`concat_arrays` / `concat_batches`) compute kernels for Crystal.

## Features

- **Row Gather (`Kernels.take`, `Kernels.take_nullable`):** Gathers elements across all Arrow types (`PrimitiveArray`, `BooleanArray`, `Utf8ViewArray`, `BinaryViewArray`, `Decimal128Array`, `IntervalArray`, `NullColumnArray`, `ConstantArray`, `ListArray`, `StructArray`, `MapArray`, `DictionaryArray`), with specialized typed helpers (`take_primitive`, `take_boolean`, `take_utf8_view`, `take_binary_view`, `take_decimal128`, `take_interval`, `take_dictionary`, `take_list`, `take_map`, `take_struct`), automatic dead-buffer compaction for view arrays, and SQL outer-join negative-index null emission via `take_nullable`.
- **Filtering & Batch Compaction (`Kernels.filter`, `Kernels.filter_batch`, `Kernels.compact`):** Materializes rows selected by a `BooleanArray` mask or compacts a filtered `RecordBatch` carrying a `SelectionVector` into a dense batch.
- **Conditional Selection (`Kernels.zip` / `Kernels.if_then_else`):** Vectorized ternary selection combining a `BooleanArray` mask with two same-type `ColumnArray`s (including `ConstantArray` and `NullColumnArray` support).
- **Concatenation (`Kernels.concat_arrays`, `Kernels.concat_batches`, `ListArray.from_arrays`):** Concatenates same-type arrays or `RecordBatch`es (preserving changelog `ops` and deduplicating/compacting `Utf8View`/`BinaryView` data buffers).
- **Gather From Several Arrays (`Kernels.interleave`):** Picks `{array, row}` pairs from any number of same-type arrays, in time proportional to the rows picked.
- **Every Arrow Type:** All of these kernels take every column type, including `Float16`, decimals of all widths, `FixedSizeBinary`, `FixedSizeList`, `ListView`, unions, and run-end encoded columns, at any nesting depth. Nested values are copied stretch by stretch. A row that must be null in a union (which has no nulls of its own) becomes a null of its first nullable member. Run ends that no longer fit their type raise `OverflowError`.
- **Dictionary Merging (`Arrow::DictionaryUnifier`):** `concat_arrays`, `zip` and `interleave` of dictionary columns merge equal values, so that the result holds each once. Equal dictionaries, or ones that extend another, are recognised without rewriting keys.
- **Constant Materialization (`Kernels.materialize_constant`):** Expands an O(1)-memory `ConstantArray` into a dense flat array.

## Installation

Add this to your application's `shard.yml`:

```yaml
dependencies:
  arrow-select:
    github: arrow-cr/arrow-select
    version: ~> 1.0.0
```

## Quick Example

```crystal
require "arrow-select"

pool = Arrow::MemoryPool.new
values = Arrow::Int64Array.from_values([10_i64, 20_i64, 30_i64, 40_i64], pool: pool)
mask = Arrow::BooleanArray.from_values([true, false, true, false], pool: pool)

filtered = Arrow::Kernels.filter(values, mask, pool: pool).as(Arrow::Int64Array)
puts filtered.to_a # => [10_i64, 30_i64]

extra = Arrow::Int64Array.from_values([50_i64, 60_i64], pool: pool)
combined = Arrow::Kernels.concat_arrays([filtered, extra] of Arrow::ColumnArray, pool: pool).as(Arrow::Int64Array)
puts combined.to_a # => [10_i64, 30_i64, 50_i64, 60_i64]

combined.release
extra.release
filtered.release
mask.release
values.release
pool.trim_cache
```

## Testing

```bash
crystal tool format --check src spec
crystal spec
crystal spec -Dexecution_context
crystal spec --release -Darrow_gc_stress # finds buffers used after they were garbage-collected
```

## License

MIT
