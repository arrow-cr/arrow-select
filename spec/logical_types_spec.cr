require "./spec_helper"

private alias K = Arrow::Kernels
private alias DT = Arrow::DataType

private def bytes(values : Slice)
  Arrow::AlignedBuffer.from_bytes(values.to_unsafe_bytes)
end

private def ints(values : Array(Int32?), type = DT.int32)
  Arrow::Int32Array.from_nullable(values, data_type: type)
end

private def selection(*rows : Int32)
  Arrow::SelectionVector.from_indices(rows.map(&.to_u32).to_a)
end

private def mask(*values : Bool?)
  Arrow::BooleanArray.from_nullable(values.to_a.map(&.as(Bool?)))
end

# The rows of any column as text.
private def rows(column : Arrow::ColumnArray) : Array(String)
  Array.new(column.length) { |i| cell(column, i) }
end

private def cell(column : Arrow::ColumnArray, i : Int32) : String
  if column.is_a?(Arrow::UnionArray)
    child, row = column.locate(i)
    return "#{column.type_id(i)}:#{cell(child, row)}"
  end
  return "-" if column.null?(i)
  case column
  when Arrow::Int32Array, Arrow::Int64Array, Arrow::Int256Array, Arrow::Float16Array then column.raw_value(i).to_s
  when Arrow::FixedSizeBinaryArray                                                   then column.raw_bytes(i).hexstring
  when Arrow::Utf8ViewArray                                                          then String.new(column.raw_bytes(i))
  when Arrow::ListArray, Arrow::ListViewArray, Arrow::FixedSizeListArray
    from, to = column.value_range(i)
    "[#{(from...to).join(" ") { |k| cell(column.values, k) }}]"
  when Arrow::StructArray        then "{#{column.children.join(" ") { |child| cell(child, i) }}}"
  when Arrow::DictionaryArray    then cell(column.values, column.key_at(i))
  when Arrow::RunEndEncodedArray then cell(column.values, column.physical_index(i))
  when Arrow::ConstantArray      then cell(column.value, 0)
  else                                raise "unexpected #{column.class}"
  end
end

# Runs every selection kernel over `a` and `b`, five rows of one type each.
private def check(a : Arrow::ColumnArray, b : Arrow::ColumnArray, null = "-")
  left, right = rows(a), rows(b)
  pair = [a, b] of Arrow::ColumnArray
  {a, b}.each(&.validate!(values: true))
  verify = ->(result : Arrow::ColumnArray, expected : Array(String)) do
    result.validate!(values: true)
    result.data_type.should eq(a.data_type)
    rows(result).should eq(expected)
    result.release
  end

  verify.call(K.take(a, selection(4, 0, 0, 3)), left.values_at(4, 0, 0, 3).to_a)
  verify.call(K.take(a, Arrow::SelectionVector.from_indices([] of UInt32)), [] of String)
  verify.call(K.take(a.slice(1, 3), selection(2, 1)), left.values_at(3, 2).to_a)
  verify.call(K.take_nullable(a, [1, -1, 4]), [left[1], null, left[4]])
  verify.call(K.filter(a, mask(true, false, nil, true, true)), left.values_at(0, 3, 4).to_a)
  verify.call(K.zip(mask(true, false, nil, true, true), a, b), [left[0], right[1], right[2], left[3], left[4]])
  verify.call(K.concat_arrays(pair), left + right)
  verify.call(K.concat_arrays([a.slice(2, 2), b.slice(0, 1)] of Arrow::ColumnArray), [left[2], left[3], right[0]])
  verify.call(K.interleave(pair, [{1, 4}, {0, 2}, {0, 3}, {1, 0}]), [right[4], left[2], left[3], right[0]])
  verify.call(K.materialize_constant(Arrow::ConstantArray.new(a.slice(1, 1), 3)), [left[1]] * 3)
  verify.call(K.zip(mask(true, false, nil, true, true), Arrow::NullColumnArray.new(5), b), [null, right[1], right[2], null, null])
  expect_raises(Arrow::IndexOutOfBoundsError) { K.take(a, selection(0, 5)) }
  expect_raises(Arrow::IndexOutOfBoundsError) { K.take_nullable(a, [5]) }
end

describe "selection kernels for every type" do
  it "handles Float16, Decimal256 and types stored as integers" do
    half = ->(values : Array(Float64?)) { Arrow::Float16Array.from_nullable(values.map { |v| v.try { |x| Arrow::Float16.new(x) } }) }
    check(half.call([1.5, nil, -2.0, 0.25, 8.0] of Float64?), half.call([3.0, 4.0, nil, 5.0, 6.0] of Float64?))
    wide = ->(values : Array(Int32?)) { Arrow::Int256Array.from_nullable(values.map { |v| v.try { |x| Arrow::Int256.new(x) } }, data_type: DT.decimal256(50, 3)) }
    check(wide.call([1, nil, -2, 3, 4]), wide.call([5, 6, 7, nil, 8]))
    check(ints([1, 2, nil, 4, 5], DT.decimal32(5, 2)), ints([6, 7, 8, 9, nil], DT.decimal32(5, 2)))
    check(ints([1, 2, nil, 4, 5], DT.time32), ints([6, 7, 8, 9, nil], DT.time32))
    expect_raises(Arrow::TypeError) do
      K.concat_arrays([ints([1], DT.decimal32(5, 2)), ints([1], DT.decimal32(5, 1))] of Arrow::ColumnArray)
    end
  end

  it "handles FixedSizeBinary of common and odd widths" do
    {0, 1, 3, 16}.each do |width|
      type = DT.fixed_size_binary(width)
      validity = Arrow::ValidityBitmap.from_bools([true, true, false, true, true])
      a = Arrow::FixedSizeBinaryArray.new(bytes(Bytes.new(5 * width, &.to_u8)), 5, validity, type)
      b = Arrow::FixedSizeBinaryArray.new(bytes(Bytes.new(5 * width) { |i| 255_u8 - i }), 5, nil, type)
      check(a, b)
    end
  end

  it "handles lists of every layout, with elements under null rows" do
    validity = -> { Arrow::ValidityBitmap.from_bools([true, false, true, true, true]).as(Arrow::ValidityBitmap?) }
    child = -> { ints([1, 2, nil, 4, 5, 6, 7, 8, 9, 10]) }
    list = ->(offsets : Slice(Int32), valid : Arrow::ValidityBitmap?) { Arrow::ListArray.new(bytes(offsets), child.call, 5, valid).as(Arrow::ColumnArray) }
    check(list.call(Slice[1, 3, 5, 5, 8, 9], validity.call), list.call(Slice[0, 0, 4, 6, 6, 10], nil))
    check(Arrow::FixedSizeListArray.new(child.call, 2, 5, validity.call), Arrow::FixedSizeListArray.new(child.call, 2, 5))
    view = ->(offsets : Slice(Int32), sizes : Slice(Int32), valid : Arrow::ValidityBitmap?) do
      Arrow::ListViewArray.new(bytes(offsets), bytes(sizes), child.call, 5, valid).as(Arrow::ColumnArray)
    end
    check(view.call(Slice[8, 0, 2, 2, 0], Slice[2, 3, 3, 1, 0], validity.call), view.call(Slice[0, 0, 0, 0, 5], Slice[9, 9, 9, 9, 1], nil))
    check(list.call(Slice[0, 2, 4, 6, 8, 10], nil), list.call(Slice[0, 0, 0, 0, 0, 0], validity.call))
  end

  it "copies only the lists in use when few of a list view are taken" do
    values = ints(Array(Int32?).new(1000, &.itself))
    view = Arrow::ListViewArray.new(bytes(Slice[990, 0, 5]), bytes(Slice[3, 900, 2]), values, 3)
    taken = K.take(view, selection(0, 2)).as(Arrow::ListViewArray)
    rows(taken).should eq(["[990 991 992]", "[5 6]"])
    taken.values.length.should eq(5)
    K.take(view, selection(1)).as(Arrow::ListViewArray).values.length.should eq(1000)
  end

  it "takes many rows of fixed-size lists, whatever their elements are" do
    n = 150
    order = Array.new(200) { |i| (i * 37 % n).to_u32 }
    sel = Arrow::SelectionVector.from_indices(order)
    text = Array(String?).new(n * 9) { |i| i % 5 == 0 ? nil : i % 3 == 0 ? "a string beyond the inline size #{i}" : i.to_s }
    numbers = Array(Int32?).new(n * 9) { |i| i % 7 == 0 ? nil : i }
    {1, 3, 8, 9}.each do |size|
      validity = Arrow::ValidityBitmap.from_bools(Array.new(n + 2) { |i| i % 11 != 4 })
      children = [
        ints(numbers), ints(numbers.map { |v| v || 0 }), Arrow::Utf8ViewArray.from_nullable(text),
        Arrow::ConstantArray.new(ints([7]), n * 9), Arrow::DictionaryArray.encode(Arrow::Utf8ViewArray.from_nullable(text)),
      ] of Arrow::ColumnArray
      children.each do |child|
        lists = Arrow::FixedSizeListArray.new(child.slice(size, child.length - size), size, n - 1, validity.slice(1, n - 1))
        whole = rows(lists)
        inside = order.select { |i| i < n - 1 }
        taken = K.take(lists, Arrow::SelectionVector.from_indices(inside))
        taken.validate!(values: true)
        rows(taken).should eq(inside.map { |i| whole[i] })
        kept = K.filter(lists, Arrow::BooleanArray.from_values(Array.new(n - 1) { |i| i % 3 == 0 }))
        rows(kept).should eq((0...n - 1).select(&.divisible_by?(3)).map { |i| whole[i] })
      end
    end
    sel.release
  end

  it "takes list views without copying their elements, and refuses views outside of them" do
    with_checked_pool do |pool|
      n = 150
      offsets = Arrow::AlignedBuffer.allocate(n * 4, pool: pool)
      sizes = Arrow::AlignedBuffer.allocate(n * 4, pool: pool)
      n.times { |i| offsets.as_ptr(Int32)[i] = i * 7 % n; sizes.as_ptr(Int32)[i] = i % 3 }
      offsets.as_ptr(Int32)[4] = -9 # below a null
      validity = Arrow::ValidityBitmap.from_bools(Array.new(n) { |i| i % 11 != 4 }, pool)
      values = Arrow::Int32Array.from_values(Array.new(n + 2, &.itself), pool: pool)
      lists = Arrow::ListViewArray.new(offsets, sizes, values, n, validity)
      order = Array.new(200) { |i| (i * 37 % n).to_u32 }
      sel = Arrow::SelectionVector.from_indices(order, pool: pool)
      taken = K.take(lists, sel, pool).as(Arrow::ListViewArray)
      taken.values.as(Arrow::Int32Array).values_ptr.should eq(values.values_ptr)
      expected = order.map { |i| i % 11 == 4 ? "-" : "[#{(0_u32...i % 3).join(" ") { |k| i * 7 % n + k }}]" }
      rows(taken).should eq(expected)
      taken.release

      offsets.as_ptr(Int32)[order[199]] = n + 2
      sizes.as_ptr(Int32)[order[199]] = 1
      expect_raises(Arrow::ValidationError) { K.take(lists, sel, pool) }
      offsets.as_ptr(Int32)[order[199]] = -1
      expect_raises(Arrow::ValidationError) { K.take(lists, sel, pool) }
      sel.release
      lists.release
    end
  end

  it "keeps the nulls inside unions and runs out of the nullability of a column" do
    type = DT.union([Arrow::Field.new("n", DT.int32)], Arrow::UnionMode::Sparse, [3_i8])
    union = Arrow::UnionArray.new(bytes(Bytes[3, 3, 3]), [ints([1, nil, 3])] of Arrow::ColumnArray, 3, type)
    runs = Arrow::RunEndEncodedArray.new(ints([1, 3]), ints([nil, 5]), 3)
    schema = Arrow::Schema.new([Arrow::Field.new("u", type, nullable: false), Arrow::Field.new("r", runs.data_type, nullable: false)])
    batch = Arrow::RecordBatch.new(schema, [union, runs] of Arrow::ColumnArray, 3)
    joined = K.concat_batches([batch, batch], schema)
    rows(joined[0]).should eq(["3:1", "3:-", "3:3"] * 2)
    rows(joined[1]).should eq(["-", "5", "5"] * 2)
    kept = K.compact(batch.with_selection(selection(0, 1)))
    rows(kept[0]).should eq(["3:1", "3:-"])
    kept = K.filter_batch(batch, mask(true, false, false), compact_threshold: 0.9)
    rows(kept[1]).should eq(["-"])
    expect_raises(Arrow::SchemaError) do
      Arrow::RecordBatch.new(Arrow::Schema.new([Arrow::Field.new("n", DT.int32, nullable: false)]), [ints([1, nil, 3])] of Arrow::ColumnArray, 3)
    end
  end

  it "handles sparse and dense unions, keeping dense offsets in order" do
    text = -> { Arrow::Utf8ViewArray.from_nullable(["a", nil, "a string beyond the inline size", "c", "d"] of String?) }
    fields = [Arrow::Field.new("n", DT.int32), Arrow::Field.new("s", DT.utf8)]
    sparse = DT.union(fields, Arrow::UnionMode::Sparse, [3_i8, 7_i8])
    dense = DT.union(fields, Arrow::UnionMode::Dense, [3_i8, 7_i8])
    children = -> { [ints([1, 2, nil, 4, 5]), text.call] of Arrow::ColumnArray }
    a = Arrow::UnionArray.new(bytes(Bytes[3, 7, 7, 3, 3]), children.call, 5, sparse)
    b = Arrow::UnionArray.new(bytes(Bytes[7, 7, 3, 3, 7]), children.call, 5, sparse)
    check(a, b, "3:-")
    a = Arrow::UnionArray.new(bytes(Bytes[3, 7, 7, 3, 3]), children.call, 5, dense, bytes(Slice[0, 2, 3, 1, 2]))
    b = Arrow::UnionArray.new(bytes(Bytes[7, 7, 3, 3, 7]), children.call, 5, dense, bytes(Slice[1, 2, 0, 1, 4]))
    check(a, b, "3:-")
    taken = K.take(a, selection(4, 3, 2, 1, 0)).as(Arrow::UnionArray)
    taken.offsets_ptr?.not_nil!.to_slice(5).to_a.should eq([0, 1, 0, 1, 2])
  end

  it "handles run-end encoding and merges adjacent runs" do
    a = Arrow::RunEndEncodedArray.new(ints([2, 3, 5]), Arrow::Utf8ViewArray.from_nullable(["x", nil, "y"]), 5)
    b = Arrow::RunEndEncodedArray.new(ints([4, 9]), Arrow::Utf8ViewArray.from_nullable(["p", "q"]), 5)
    check(a, b)
    K.take(a, selection(0, 1, 0, 3, 4)).as(Arrow::RunEndEncodedArray).run_ends.length.should eq(2)
    small = Arrow::RunEndEncodedArray.new(Arrow::Int16Array.from_values([30_000_i16]), ints([1]), 30_000)
    expect_raises(OverflowError, /Int16/) { K.concat_arrays([small, small] of Arrow::ColumnArray) }
  end

  it "unifies dictionaries of the new types and handles them inside structs" do
    type = DT.fixed_size_binary(2)
    values = ->(data : Bytes) { Arrow::FixedSizeBinaryArray.new(bytes(data), data.size // 2, nil, type) }
    a = Arrow::DictionaryArray.new(ints([0, 1, nil, 1, 0]), values.call(Bytes[1, 1, 2, 2]))
    b = Arrow::DictionaryArray.new(ints([1, 0, 0, nil, 1]), values.call(Bytes[3, 3, 1, 1]))
    check(a, b)
    K.concat_arrays([a, b] of Arrow::ColumnArray).as(Arrow::DictionaryArray).values.length.should eq(3)
    check(
      Arrow::StructArray.new(["d", "i"], [a, ints([1, 2, 3, 4, nil])] of Arrow::ColumnArray, 5),
      Arrow::StructArray.new(["d", "i"], [b, ints([nil, 6, 7, 8, 9])] of Arrow::ColumnArray, 5),
    )
    lists = Arrow::DictionaryArray.new(ints([0, 1, 0, 1, 1]), Arrow::FixedSizeListArray.new(ints([1, 2, 3, nil]), 2, 2))
    other = Arrow::DictionaryArray.new(ints([0, 1, 0, 1, 1]), Arrow::FixedSizeListArray.new(ints([3, nil, 9, 9]), 2, 2))
    check(lists, other)
    K.concat_arrays([lists, other] of Arrow::ColumnArray).as(Arrow::DictionaryArray).values.length.should eq(3)
  end
end

describe "selection kernels given released arrays" do
  it "raise ReleasedError and leave no memory behind" do
    with_checked_pool do |pool|
      keep = Arrow::BooleanArray.from_nullable([true, false, true] of Bool?, pool: pool)
      picks = Arrow::SelectionVector.from_indices([2_u32, 0_u32], pool: pool)
      {DT.int64, DT.fixed_size_list(DT.int64, 2), DT.utf8, DT.boolean, DT.decimal256}.each do |type|
        empty = Arrow.empty_array(type, pool)
        array = K.take_nullable(empty, [-1, -1, -1], pool)
        {array, empty}.each(&.release)
        expect_raises(Arrow::ReleasedError) { K.take(array, picks, pool) }
        expect_raises(Arrow::ReleasedError) { K.take_nullable(array, [0, -1], pool) }
        expect_raises(Arrow::ReleasedError) { K.filter(array, keep, pool) }
        expect_raises(Arrow::ReleasedError) { K.zip(keep, array, array, pool) }
        expect_raises(Arrow::ReleasedError) { K.concat_arrays([array, array] of Arrow::ColumnArray, pool) }
        expect_raises(Arrow::ReleasedError) { K.interleave([array, array] of Arrow::ColumnArray, [{0, 1}, {1, 0}], pool) }
      end
      {picks, keep}.each(&.release)
    end
  end
end

describe "concatenation of lists" do
  it "leaves out the elements of null rows, wherever they are" do
    with_checked_pool do |pool|
      values = Arrow::Int32Array.from_values((0...500).to_a, pool: pool)
      # A row of nulls that have elements, or have none, before and after a word of the validity.
      {[] of Int32, [0], [3, 63], [64], [140, 141], [199]}.each do |hidden|
        offsets = Arrow::AlignedBuffer.allocate(201_i64 * 4, pool: pool)
        at = 7
        valid = Array(Bool).new(200) { |i| i % 9 != 5 && !hidden.includes?(i) }
        201.times do |i|
          offsets.as_ptr(Int32)[i] = at
          at += 2 if i < 200 && (valid[i] || hidden.includes?(i))
        end
        list = Arrow::ListArray.new(offsets, values.retain, 200, Arrow::ValidityBitmap.from_bools(valid, pool))
        part = list.slice(2, 197)
        expected = [list, part, list].flat_map { |one| Array.new(one.length) { |i| one.null?(i) ? nil : one.value_range(i).map(&.itself) } }
        result = K.concat_arrays([list, part, list] of Arrow::ColumnArray, pool).as(Arrow::ListArray)
        result.validate!(values: true)
        Array.new(result.length) { |i| result.null?(i) ? nil : {result.value_range(i)[0], result.value_range(i)[1]} }.map(&.try { |(from, to)| (from...to).map { |k| result.values.as(Arrow::Int32Array)[k] } }).should eq(
          expected.map(&.try { |(from, to)| (from...to).to_a }))
        result.values.length.should eq(2 * expected.count { |row| row })
        {result, part, list}.each(&.release)
      end
      values.release
    end
  end
end

describe "selection kernels given views that point outside their data buffers" do
  it "raise IndexOutOfBoundsError" do
    with_checked_pool do |pool|
      damaged = ->(index : Int32, offset : Int32, buffers : Int32, row : Int32) do
        views = Arrow::AlignedBuffer.allocate(70_i64 * sizeof(Arrow::StringView), pool: pool, zero: true)
        views.as_ptr(Arrow::StringView)[row] = Arrow::StringView.new(20, 0_u32, index, offset)
        data = Array.new(buffers) { Arrow::AlignedBuffer.allocate(4096_i64, pool: pool, zero: true) }
        Arrow::Utf8ViewArray.new(views, data, 70)
      end
      plain = Arrow::Utf8ViewArray.from_values(Array.new(70) { |i| "a value of its own, row #{i}" }, pool: pool)
      gaps = Arrow::Utf8ViewArray.from_nullable(Array.new(70) { |i| i == 9 ? nil : "x" }, pool: pool)
      ones = Arrow::BooleanArray.from_values(Array.new(70, true), pool: pool)
      zeros = Arrow::BooleanArray.from_values(Array.new(70, false), pool: pool)

      # A buffer that does not exist, before or after the indices of both sides are joined, in the
      # first 64 rows and in the rest. Rows the mask leaves out are not looked at.
      { {5, 0, 1}, {-1, 0, 1}, {1, 0, 1}, {1_000_000_000, 0, 1}, {0, 0, 0} }.each_cartesian({1, 65}) do |(index, offset, buffers), row|
        bad = damaged.call(index, offset, buffers, row)
        {plain, gaps}.each do |other|
          expect_raises(Arrow::IndexOutOfBoundsError) { K.zip(ones, bad, other, pool) } unless buffers == 0 && other.same?(gaps)
          expect_raises(Arrow::IndexOutOfBoundsError) { K.zip(zeros, other, bad, pool) } unless buffers == 0 && other.same?(gaps)
          kept = K.zip(zeros, bad, other, pool)
          kept.value_equal?(other).should be_true
          kept.release
        end
        expect_raises(Arrow::IndexOutOfBoundsError) { K.concat_arrays([plain, bad] of Arrow::ColumnArray, pool) }
        bad.release
      end

      # An offset past the end, met when few of the bytes are left and get copied together.
      bad = damaged.call(0, 1 << 30, 1, 1)
      expect_raises(Arrow::IndexOutOfBoundsError) { K.zip(ones, bad, gaps, pool) }
      expect_raises(Arrow::IndexOutOfBoundsError) { K.filter(bad, ones, pool) }
      {bad, plain, gaps, ones, zeros}.each(&.release)
    end
  end
end
