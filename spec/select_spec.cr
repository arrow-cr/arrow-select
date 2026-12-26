require "./spec_helper"

private alias K = Arrow::Kernels

describe "Arrow Select / Take / Concat Kernels" do
  it "supports take, take_nullable, concat_arrays, and zip across all extended array types" do
    with_checked_pool do |pool|
      sel = Arrow::SelectionVector.from_indices([2_u32, 0_u32], pool: pool)
      null_idx = [1, -1, 0]

      raw_u = Arrow::Utf8ViewArray.from_nullable(["a", nil, "long-dict-entry-value"], pool: pool)
      dict = Arrow::DictionaryArray.encode(raw_u, pool: pool)
      raw_u.release

      t_dict = K.take(dict, sel, pool).as(Arrow::DictionaryArray)
      t_dict.value_string_at(0).should eq("long-dict-entry-value")
      t_dict.value_string_at(1).should eq("a")

      tn_dict = K.take_nullable(dict, null_idx, pool).as(Arrow::DictionaryArray)
      tn_dict.value_string_at?(0).should be_nil
      tn_dict.value_string_at?(1).should be_nil
      tn_dict.value_string_at(2).should eq("a")

      c_dict = K.concat_arrays([t_dict, tn_dict] of Arrow::ColumnArray, pool).as(Arrow::DictionaryArray)
      c_dict.length.should eq(5)
      c_dict.value_string_at(0).should eq("long-dict-entry-value")
      c_dict.value_string_at(1).should eq("a")
      c_dict.value_string_at?(2).should be_nil
      c_dict.value_string_at?(3).should be_nil
      c_dict.value_string_at(4).should eq("a")
      c_dict.release
      tn_dict.release
      t_dict.release
      dict.release

      ca = Arrow::ConstantArray.new(Arrow::Int64Array.from_values([42_i64], pool: pool), 3)
      tn_ca = K.take_nullable(ca, [0, -1, 2], pool).as(Arrow::Int64Array)
      tn_ca.to_a.should eq([42_i64, nil, 42_i64])
      c_ca = K.concat_arrays([ca, tn_ca] of Arrow::ColumnArray, pool).as(Arrow::Int64Array)
      c_ca.to_a.should eq([42_i64, 42_i64, 42_i64, 42_i64, nil, 42_i64])
      c_ca.release
      tn_ca.release
      ca.release

      bv = Arrow::BinaryViewArray.from_nullable([Bytes[1], nil, Bytes[2, 3]], pool: pool)
      t_bv = K.take(bv, sel, pool).as(Arrow::BinaryViewArray)
      tn_bv = K.take_nullable(bv, null_idx, pool).as(Arrow::BinaryViewArray)
      c_bv = K.concat_arrays([t_bv, tn_bv] of Arrow::ColumnArray, pool).as(Arrow::BinaryViewArray)
      c_bv.to_a.should eq([Bytes[2, 3], Bytes[1], nil, nil, Bytes[1]])
      c_bv.release
      tn_bv.release
      t_bv.release
      bv.release

      dec = Arrow::Decimal128Array.from_nullable([10_i128, nil, 30_i128], 10, 2, pool: pool)
      t_dec = K.take(dec, sel, pool).as(Arrow::Decimal128Array)
      tn_dec = K.take_nullable(dec, null_idx, pool).as(Arrow::Decimal128Array)
      c_dec = K.concat_arrays([t_dec, tn_dec] of Arrow::ColumnArray, pool).as(Arrow::Decimal128Array)
      c_dec.to_a.should eq([30_i128, 10_i128, nil, nil, 10_i128])
      c_dec.release
      tn_dec.release
      t_dec.release
      dec.release

      iv1 = Arrow::IntervalMonthDayNano.new(1, 0, 0_i64)
      iv3 = Arrow::IntervalMonthDayNano.new(3, 2, 1_i64)
      iv = Arrow::IntervalArray.from_month_day_nano([iv1, nil, iv3], pool: pool)
      t_iv = K.take(iv, sel, pool).as(Arrow::IntervalArray)
      tn_iv = K.take_nullable(iv, null_idx, pool).as(Arrow::IntervalArray)
      c_iv = K.concat_arrays([t_iv, tn_iv] of Arrow::ColumnArray, pool).as(Arrow::IntervalArray)
      c_iv.to_a.should eq([iv3, iv1, nil, nil, iv1])
      c_iv.release
      tn_iv.release
      t_iv.release
      iv.release

      na = Arrow::NullColumnArray.new(3)
      t_na = K.take(na, sel, pool).as(Arrow::NullColumnArray)
      tn_na = K.take_nullable(na, null_idx, pool).as(Arrow::NullColumnArray)
      c_na = K.concat_arrays([t_na, tn_na] of Arrow::ColumnArray, pool).as(Arrow::NullColumnArray)
      c_na.length.should eq(5)
      c_na.release
      tn_na.release
      t_na.release
      na.release

      mb = Arrow::MapArrayBuilder.new(3, pool: pool)
      mb.append_map(1)
      mb.append_null
      mb.append_map(2)
      map_arr = mb.finish(
        Arrow::Utf8ViewArray.from_values(["a", "b", "c"], pool: pool),
        Arrow::Int64Array.from_values([1_i64, 2_i64, 3_i64], pool: pool)
      )
      t_map = K.take(map_arr, sel, pool).as(Arrow::MapArray)
      tn_map = K.take_nullable(map_arr, null_idx, pool).as(Arrow::MapArray)
      c_map = K.concat_arrays([t_map, tn_map] of Arrow::ColumnArray, pool).as(Arrow::MapArray)
      c_map.length.should eq(5)
      c_map.map_length(0).should eq(2)
      c_map.map_length(1).should eq(1)
      c_map.null?(2).should be_true
      c_map.null?(3).should be_true
      c_map.map_length(4).should eq(1)
      c_map.release
      tn_map.release
      t_map.release
      map_arr.release

      mask = Arrow::BooleanArray.from_nullable([true, false, nil, true], pool: pool)
      t_i = Arrow::Int64Array.from_nullable([10_i64, 20_i64, 30_i64, nil], pool: pool)
      f_i = Arrow::Int64Array.from_nullable([100_i64, 200_i64, 300_i64, 400_i64], pool: pool)
      z_i = K.zip(mask, t_i, f_i, pool).as(Arrow::Int64Array)
      z_i.to_a.should eq([10_i64, 200_i64, 300_i64, nil])
      z_i.release

      t_s = Arrow::ConstantArray.new(Arrow::Utf8ViewArray.from_values(["yes-long-constant-string"], pool: pool), 4)
      f_s = Arrow::Utf8ViewArray.from_nullable(["n0", "n1-very-long-string-falsy", nil, "n3"], pool: pool)
      z_s = K.if_then_else(mask, t_s, f_s, pool).as(Arrow::Utf8ViewArray)
      z_s.to_a.should eq(["yes-long-constant-string", "n1-very-long-string-falsy", nil, "yes-long-constant-string"])
      z_s.release
      f_s.release
      t_s.release
      f_i.release
      t_i.release
      mask.release
      sel.release
    end
  end

  it "filters batches with late materialization above threshold, compacts below threshold, and concatenates batches" do
    with_checked_pool do |pool|
      schema = Arrow::Schema.new([
        Arrow::Field.new("x", Arrow::DataType.int64, nullable: false),
        Arrow::Field.new("tag", Arrow::DataType.utf8_view, nullable: false),
      ])

      xs = Arrow::Int64Array.from_values((0_i64...100_i64).to_a, pool: pool)
      tags = Arrow::Utf8ViewArray.from_values((0...100).map { |i| i.even? ? "even" : "odd-long-payload-string-#{i}" }, pool: pool)
      batch = Arrow::RecordBatch.new(schema, [xs, tags] of Arrow::ColumnArray)

      mask50 = Arrow::BooleanArray.from_values((0...100).map { |i| i >= 50 }, pool: pool)
      lazy_filtered = K.filter_batch(batch, mask50, pool, compact_threshold: 0.25)
      lazy_filtered.filtered?.should be_true
      lazy_filtered.row_count.should eq(50)
      lazy_filtered.physical_row_count.should eq(100)

      mask5 = Arrow::BooleanArray.from_values((0...100).map { |i| i >= 95 }, pool: pool)
      compacted = K.filter_batch(batch, mask5, pool, compact_threshold: 0.25)
      compacted.filtered?.should be_false
      compacted.row_count.should eq(5)
      compacted["x"].as(Arrow::Int64Array).to_a.should eq([95_i64, 96_i64, 97_i64, 98_i64, 99_i64])

      combined = K.concat_batches([lazy_filtered, compacted], schema, pool)
      combined.filtered?.should be_false
      combined.row_count.should eq(55)
      combined["x"].as(Arrow::Int64Array)[0].should eq(50_i64)
      combined["x"].as(Arrow::Int64Array)[54].should eq(99_i64)

      combined.release
      compacted.release
      mask5.release
      lazy_filtered.release
      mask50.release
      batch.release
    end
  end

  it "gives concatenated batches the requested schema, however many there are" do
    with_checked_pool do |pool|
      x = Arrow::Field.new("x", Arrow::DataType.int64)
      extra = Arrow::Field.new("extra", Arrow::DataType.int64)
      columns = [Arrow::Int64Array.from_values([1_i64, 2_i64], pool: pool), Arrow::Int64Array.from_values([3_i64, 4_i64], pool: pool)] of Arrow::ColumnArray
      batch = Arrow::RecordBatch.new(Arrow::Schema.new([x, extra]), columns)
      wanted = Arrow::Schema.new([x.with_name("renamed")], {"origin" => "merge"})

      {1, 2}.each do |count|
        result = K.concat_batches(Array.new(count, batch), wanted, pool)
        result.schema.equals_with_metadata?(wanted).should be_true
        result.columns.size.should eq(1)
        result["renamed"].as(Arrow::Int64Array).to_a.should eq([1_i64, 2_i64] * count)
        result.release
        wide = Arrow::Schema.new([x, extra, x.with_name("missing")])
        expect_raises(Arrow::SchemaError, /2 columns/) { K.concat_batches(Array.new(count, batch), wide, pool) }
      end
      batch.release
    end
  end

  it "constructs ListArray from per-row ColumnArrays via ListArray.from_arrays" do
    with_checked_pool do |pool|
      a0 = Arrow::Utf8ViewArray.from_values(["alpha", "beta"], pool: pool)
      a2 = Arrow::Utf8ViewArray.from_values(["gamma_very_long_string_value"], pool: pool)
      begin
        list = Arrow::ListArray.from_arrays(pool, [a0.as(Arrow::ColumnArray?), nil, a2.as(Arrow::ColumnArray?)])
        begin
          list.length.should eq(3)
          list.null_count.should eq(1)
          s0 = list.list_slice(0).as(Arrow::Utf8ViewArray)
          s2 = list.list_slice(2).as(Arrow::Utf8ViewArray)
          begin
            s0.to_a.should eq(["alpha", "beta"])
            s2.to_a.should eq(["gamma_very_long_string_value"])
          ensure
            s0.release
            s2.release
          end
        ensure
          list.release
        end

        all_null_list = Arrow::ListArray.from_arrays(pool, [nil, nil] of Arrow::ColumnArray?, Arrow::DataType.utf8_view)
        all_null_list.length.should eq(2)
        all_null_list.null_count.should eq(2)
        all_null_list.data_type.should eq(Arrow::DataType.list(Arrow::DataType.utf8_view))
        all_null_list.release
      ensure
        a0.release
        a2.release
      end
    end
  end

  it "validates data types in concat_arrays across intervals, decimals, primitives, and nested types" do
    with_checked_pool do |pool|
      ym = Arrow::IntervalArray.from_year_month([1_i32, 2_i32], pool: pool)
      mdn = Arrow::IntervalArray.from_month_day_nano([Arrow::IntervalMonthDayNano.new(1, 2, 3_i64)], pool: pool)
      expect_raises(Arrow::TypeError) { K.concat_arrays([ym, mdn] of Arrow::ColumnArray, pool) }
      mdn.release
      ym.release

      d1 = Arrow::Decimal128Array.from_values([100_i128], 10, 2, pool: pool)
      d2 = Arrow::Decimal128Array.from_values([100_i128], 10, 3, pool: pool)
      expect_raises(Arrow::TypeError) { K.concat_arrays([d1, d2] of Arrow::ColumnArray, pool) }
      d2.release
      d1.release

      i64 = Arrow::Int64Array.from_values([1_i64], pool: pool)
      ts = Arrow::Int64Array.from_values([1_i64], pool: pool, data_type: Arrow::DataType.timestamp(Arrow::TimeUnit::Microsecond))
      expect_raises(Arrow::TypeError) { K.concat_arrays([i64, ts] of Arrow::ColumnArray, pool) }
      ts.release
      i64.release

      l1 = Arrow::ListArray.from_int64_lists([[1_i64]], pool: pool)
      l2 = Arrow::ListArray.from_utf8_lists([["a"]], pool: pool)
      expect_raises(Arrow::TypeError) { K.concat_arrays([l1, l2] of Arrow::ColumnArray, pool) }
      l2.release
      l1.release

      s1 = Arrow::StructArray.new(["a"], [Arrow::Int64Array.from_values([1_i64], pool: pool)] of Arrow::ColumnArray)
      s2 = Arrow::StructArray.new(["b"], [Arrow::Int64Array.from_values([2_i64], pool: pool)] of Arrow::ColumnArray)
      expect_raises(Arrow::TypeError) { K.concat_arrays([s1, s2] of Arrow::ColumnArray, pool) }
      s2.release
      s1.release
    end
  end

  it "preserves child alignment in concat_lists and concat_maps when NULL rows have non-empty offset spans" do
    with_checked_pool do |pool|
      # ListArray with offsets [0, 2, 5, 7] where row 1 is NULL despite span [2..5)
      off_buf = Arrow::AlignedBuffer.allocate(4_i64 * sizeof(Int32), pool: pool)
      op = off_buf.as_ptr(Int32)
      op[0] = 0_i32
      op[1] = 2_i32
      op[2] = 5_i32
      op[3] = 7_i32
      vals = Arrow::Int64Array.from_values([10_i64, 20_i64, 999_i64, 998_i64, 997_i64, 30_i64, 40_i64], pool: pool)
      vbm = Arrow::ValidityBitmap.from_bools([true, false, true], pool: pool)
      list1 = Arrow::ListArray.new(off_buf, vals, 3, vbm)
      list2 = Arrow::ListArray.from_int64_lists([[50_i64]], pool: pool)

      merged = K.concat_arrays([list1, list2] of Arrow::ColumnArray, pool).as(Arrow::ListArray)
      merged.length.should eq(4)
      merged.null?(0).should be_false
      merged.null?(1).should be_true
      merged.null?(2).should be_false
      merged.null?(3).should be_false

      s0 = merged.list_slice(0).as(Arrow::Int64Array)
      s2 = merged.list_slice(2).as(Arrow::Int64Array)
      s3 = merged.list_slice(3).as(Arrow::Int64Array)
      s0.to_a.should eq([10_i64, 20_i64])
      s2.to_a.should eq([30_i64, 40_i64])
      s3.to_a.should eq([50_i64])
      s3.release
      s2.release
      s0.release
      merged.release

      # Sliced list starting at the null row
      sliced_l1 = list1.slice(1, 2)
      merged_sliced = K.concat_arrays([sliced_l1, list2] of Arrow::ColumnArray, pool).as(Arrow::ListArray)
      merged_sliced.length.should eq(3)
      merged_sliced.null?(0).should be_true
      ms1 = merged_sliced.list_slice(1).as(Arrow::Int64Array)
      ms2 = merged_sliced.list_slice(2).as(Arrow::Int64Array)
      ms1.to_a.should eq([30_i64, 40_i64])
      ms2.to_a.should eq([50_i64])
      ms2.release
      ms1.release
      merged_sliced.release
      sliced_l1.release

      list2.release
      list1.release

      # Same test for MapArray with NULL row having non-empty span
      moff = Arrow::AlignedBuffer.allocate(4_i64 * sizeof(Int32), pool: pool)
      mop = moff.as_ptr(Int32)
      mop[0] = 0_i32
      mop[1] = 1_i32
      mop[2] = 3_i32
      mop[3] = 4_i32
      mk = Arrow::Utf8ViewArray.from_values(["k0", "dead1", "dead2", "k3"], pool: pool)
      mv = Arrow::Int64Array.from_values([1_i64, -1_i64, -2_i64, 4_i64], pool: pool)
      mentries = Arrow::StructArray.new(["key", "value"], [mk, mv] of Arrow::ColumnArray)
      mvbm = Arrow::ValidityBitmap.from_bools([true, false, true], pool: pool)
      map1 = Arrow::MapArray.new(moff, mentries, 3, mvbm)
      mb2 = Arrow::MapArrayBuilder.new(1, pool: pool)
      mb2.append_map(1)
      map2 = mb2.finish(
        Arrow::Utf8ViewArray.from_values(["k4"], pool: pool),
        Arrow::Int64Array.from_values([5_i64], pool: pool)
      )

      m_merged = K.concat_arrays([map1, map2] of Arrow::ColumnArray, pool).as(Arrow::MapArray)
      m_merged.length.should eq(4)
      m_merged.null?(1).should be_true
      m0 = m_merged.map_slice(0)
      m2 = m_merged.map_slice(2)
      m3 = m_merged.map_slice(3)
      m0.child("key").as(Arrow::Utf8ViewArray).to_a.should eq(["k0"])
      m2.child("key").as(Arrow::Utf8ViewArray).to_a.should eq(["k3"])
      m2.child("value").as(Arrow::Int64Array).to_a.should eq([4_i64])
      m3.child("key").as(Arrow::Utf8ViewArray).to_a.should eq(["k4"])
      m3.release
      m2.release
      m0.release
      m_merged.release
      map2.release
      map1.release
    end
  end

  it "guards null view slots, compacts dead data buffers, and deduplicates shared buffers in take and concat" do
    with_checked_pool do |pool|
      # Corrupt/garbage buffer_index in NULL slot must never be read during concat
      views_buf = Arrow::AlignedBuffer.allocate(2_i64 * sizeof(Arrow::StringView), pool: pool)
      vp = views_buf.as_ptr(Arrow::StringView)
      long_str = "this-is-a-valid-outline-string!"
      dbuf = Arrow::AlignedBuffer.from_bytes(long_str.to_slice, pool: pool)
      vp[0] = Arrow::StringView.make_outline(long_str.to_unsafe, long_str.bytesize, 0, 0)
      vp[1] = Arrow::StringView.new(999, 0_u32, 999_999, 999_999) # garbage in NULL slot!
      vbm = Arrow::ValidityBitmap.from_bools([true, false], pool: pool)
      u_with_garbage_null = Arrow::Utf8ViewArray.new(views_buf, [dbuf], 2, vbm)
      u_other = Arrow::Utf8ViewArray.from_values(["another-long-outline-string!!"], pool: pool)

      c_views = K.concat_arrays([u_with_garbage_null, u_other] of Arrow::ColumnArray, pool).as(Arrow::Utf8ViewArray)
      c_views.to_a.should eq([long_str, nil, "another-long-outline-string!!"])
      c_views.release
      u_other.release
      u_with_garbage_null.release

      # Deduplicating shared buffers when concatenating slices of the same array
      big = Arrow::Utf8ViewArray.from_values((0...40).map { |i| "long-payload-string-number-#{i.to_s.rjust(4, '0')}" }, pool: pool)
      sl1 = big.slice(0, 15)
      sl2 = big.slice(15, 15)
      c_dedup = K.concat_arrays([sl1, sl2] of Arrow::ColumnArray, pool).as(Arrow::Utf8ViewArray)
      c_dedup.data_buffers.size.should eq(1)
      c_dedup.length.should eq(30)
      c_dedup[0].should eq("long-payload-string-number-0000")
      c_dedup[29].should eq("long-payload-string-number-0029")
      c_dedup.release
      sl2.release
      sl1.release

      # take empty selection -> empty data_buffers
      empty_sel = Arrow::SelectionVector.from_indices([] of UInt32, pool: pool)
      t_empty = K.take_utf8_view(big, empty_sel, pool)
      t_empty.length.should eq(0)
      t_empty.data_buffers.empty?.should be_true
      t_empty.release
      empty_sel.release

      # take single surviving row out of 40 -> compacts dead data buffer (< 50% live)
      one_sel = Arrow::SelectionVector.from_indices([7_u32], pool: pool)
      t_one = K.take_utf8_view(big, one_sel, pool)
      t_one.to_a.should eq(["long-payload-string-number-0007"])
      t_one.data_buffers.size.should eq(1)
      t_one.data_buffers[0].byte_length.should eq("long-payload-string-number-0007".bytesize)
      t_one.release
      one_sel.release
      big.release

      # take only inline strings from mixed inline/outline array -> empty data_buffers
      mixed = Arrow::Utf8ViewArray.from_values(["short", "very-long-outline-string-not-selected"], pool: pool)
      inline_sel = Arrow::SelectionVector.from_indices([0_u32], pool: pool)
      t_inline = K.take_utf8_view(mixed, inline_sel, pool)
      t_inline.to_a.should eq(["short"])
      t_inline.data_buffers.empty?.should be_true
      t_inline.release
      inline_sel.release
      mixed.release
    end
  end

  it "bounds-checks take and take_nullable indices with zero leaks" do
    with_checked_pool do |pool|
      arr = Arrow::Int64Array.from_values([10_i64, 20_i64], pool: pool)
      bad_sel = Arrow::SelectionVector.from_indices([0_u32, 2_u32], pool: pool)
      expect_raises(Arrow::IndexOutOfBoundsError) { K.take(arr, bad_sel, pool) }
      expect_raises(Arrow::IndexOutOfBoundsError) { K.take_nullable(arr, [0, 2], pool) }

      b = Arrow::BooleanArray.from_values([true, false], pool: pool)
      expect_raises(Arrow::IndexOutOfBoundsError) { K.take(b, bad_sel, pool) }
      expect_raises(Arrow::IndexOutOfBoundsError) { K.take_nullable(b, [5], pool) }

      u = Arrow::Utf8ViewArray.from_values(["a", "b"], pool: pool)
      expect_raises(Arrow::IndexOutOfBoundsError) { K.take(u, bad_sel, pool) }
      expect_raises(Arrow::IndexOutOfBoundsError) { K.take_nullable(u, [3], pool) }

      na = Arrow::NullColumnArray.new(2)
      expect_raises(Arrow::IndexOutOfBoundsError) { K.take(na, bad_sel, pool) }
      expect_raises(Arrow::IndexOutOfBoundsError) { K.take_nullable(na, [2], pool) }

      na.release
      u.release
      b.release
      bad_sel.release
      arr.release
    end
  end

  it "supports zip with NullColumnArray, rejects type mismatches, and handles multi-word primitive/boolean fast paths" do
    with_checked_pool do |pool|
      n = 150
      mask_vals = Array(Bool?).new(n) do |i|
        if i < 64
          true
        elsif i < 128
          false
        elsif i % 3 == 0
          nil
        else
          i.even?
        end
      end
      mask = Arrow::BooleanArray.from_nullable(mask_vals, pool: pool)
      t_arr = Arrow::Int64Array.from_values((0_i64...n.to_i64).to_a, pool: pool)
      f_arr = Arrow::Int64Array.from_values((1000_i64...(1000_i64 + n)).to_a, pool: pool)

      # Zero-null fast path (truthy & falsy non-null, mask nullable)
      zp = K.zip(mask, t_arr, f_arr, pool).as(Arrow::Int64Array)
      zp.validity.should be_nil
      n.times do |i|
        expected = mask_vals[i] == true ? i.to_i64 : (1000_i64 + i)
        zp[i].should eq(expected)
      end
      zp.release

      # Word-wise zip_boolean (sliced and multi-word with nulls)
      tb = Arrow::BooleanArray.from_nullable(Array(Bool?).new(n) { |i| i % 7 == 0 ? nil : true }, pool: pool)
      fb = Arrow::BooleanArray.from_nullable(Array(Bool?).new(n) { |i| i % 5 == 0 ? nil : false }, pool: pool)
      zb = K.zip(mask, tb, fb, pool).as(Arrow::BooleanArray)
      n.times do |i|
        expected = mask_vals[i] == true ? tb[i] : fb[i]
        zb[i].should eq(expected)
      end
      zb.release
      fb.release
      tb.release

      # {NullColumnArray, T} and {T, NullColumnArray}
      nulls = Arrow::NullColumnArray.new(n)
      z_nt = K.zip(mask, nulls, f_arr, pool).as(Arrow::Int64Array)
      z_nt[0].should be_nil
      z_nt[64].should eq(1064_i64)
      z_nt[129].should eq(1129_i64) # mask[129] is nil -> falsy
      z_nt.release

      z_tn = K.zip(mask, t_arr, nulls, pool).as(Arrow::Int64Array)
      z_tn[0].should eq(0_i64)
      z_tn[64].should be_nil
      z_tn[129].should be_nil
      z_tn.release
      nulls.release

      # Mismatched DataTypes raise TypeError without leaks
      ts_arr = Arrow::Int64Array.from_values((0_i64...n.to_i64).to_a, pool: pool, data_type: Arrow::DataType.timestamp(Arrow::TimeUnit::Second))
      expect_raises(Arrow::TypeError) { K.zip(mask, t_arr, ts_arr, pool) }
      ts_arr.release

      # Word-packed take_boolean (> 130 rows)
      sel_b = Arrow::SelectionVector.from_indices((0...n).reverse_each.map(&.to_u32).to_a, pool: pool)
      tb_take = K.take_boolean(mask, sel_b, pool)
      n.times { |i| tb_take[i].should eq(mask[n - 1 - i]) }
      tb_take.release
      sel_b.release

      f_arr.release
      t_arr.release
      mask.release
    end
  end

  it "filters multi-word primitive and Utf8View arrays across sparse, dense, all-true, all-false, and nullable masks" do
    with_checked_pool do |pool|
      n = 300
      vals = Array(Int64?).new(n) { |i| i % 9 == 0 ? nil : (i.to_i64 * 7_i64 - 500_i64) }
      i64_nn = Arrow::Int64Array.from_values(Array(Int64).new(n) { |i| i.to_i64 * 3_i64 }, pool: pool)
      i64_null = Arrow::Int64Array.from_nullable(vals, pool: pool)
      u_nn = Arrow::Utf8ViewArray.from_values(Array(String).new(n) { |i| i.even? ? "s#{i}" : "long-outline-payload-value-#{i}" }, pool: pool)
      u_null = Arrow::Utf8ViewArray.from_nullable(Array(String?).new(n) { |i| i % 11 == 0 ? nil : (i.even? ? "s#{i}" : "long-outline-payload-#{i}") }, pool: pool)

      # Test sparse (10%), medium (50%), dense (90%), all-true, all-false, and nullable masks
      masks = [
        Arrow::BooleanArray.from_values(Array(Bool).new(n) { |i| i % 10 == 0 }, pool: pool),
        Arrow::BooleanArray.from_values(Array(Bool).new(n) { |i| i.even? }, pool: pool),
        Arrow::BooleanArray.from_values(Array(Bool).new(n) { |i| i % 10 != 0 }, pool: pool),
        Arrow::BooleanArray.from_values(Array(Bool).new(n, true), pool: pool),
        Arrow::BooleanArray.from_values(Array(Bool).new(n, false), pool: pool),
        Arrow::BooleanArray.from_nullable(Array(Bool?).new(n) { |i| i % 7 == 0 ? nil : (i % 3 != 0) }, pool: pool),
      ]

      masks.each do |m|
        expected_idx = (0...n).select { |i| m[i] == true }

        f1 = K.filter(i64_nn, m, pool).as(Arrow::Int64Array)
        f1.to_a.should eq(expected_idx.map { |i| i64_nn[i] })
        f1.release

        f2 = K.filter(i64_null, m, pool).as(Arrow::Int64Array)
        f2.to_a.should eq(expected_idx.map { |i| i64_null[i] })
        f2.release

        f3 = K.filter(u_nn, m, pool).as(Arrow::Utf8ViewArray)
        f3.to_a.should eq(expected_idx.map { |i| u_nn[i] })
        f3.release

        f4 = K.filter(u_null, m, pool).as(Arrow::Utf8ViewArray)
        f4.to_a.should eq(expected_idx.map { |i| u_null[i] })
        f4.release
      end

      # Multi-word nullable take_primitive
      sel = Arrow::SelectionVector.from_indices(Array(UInt32).new(200) { |i| ((i * 37) % n).to_u32 }, pool: pool)
      taken = K.take_primitive(i64_null, sel, pool)
      200.times { |i| taken[i].should eq(i64_null[(i * 37) % n]) }
      taken.release
      sel.release

      masks.each(&.release)
      u_null.release
      u_nn.release
      i64_null.release
      i64_nn.release
    end
  end

  it "reuses the dictionary instead of duplicating it when concat/zip inputs share it" do
    with_checked_pool do |pool|
      first_raw = Arrow::Utf8ViewArray.from_nullable(["aa", nil, "a long dictionary value", "aa"], pool: pool)
      other_raw = Arrow::Utf8ViewArray.from_values(["zz", "aa", "zz", "zz"], pool: pool)
      dict = Arrow::DictionaryArray.encode(first_raw, pool: pool)
      other = Arrow::DictionaryArray.encode(other_raw, pool: pool)
      strings = ->(a : Arrow::DictionaryArray) { Array(String?).new(a.length) { |i| a.value_string_at?(i) } }
      size = dict.values.length
      tail = dict.slice(1, 3).as(Arrow::DictionaryArray)

      shared = K.concat_arrays([dict, tail, dict] of Arrow::ColumnArray, pool).as(Arrow::DictionaryArray)
      strings.call(shared).should eq(strings.call(dict) + strings.call(tail) + strings.call(dict))
      shared.values.length.should eq(size)

      mixed = K.concat_arrays([dict, other, dict] of Arrow::ColumnArray, pool).as(Arrow::DictionaryArray)
      strings.call(mixed).should eq(strings.call(dict) + strings.call(other) + strings.call(dict))

      mask = Arrow::BooleanArray.from_nullable([true, false, nil, true], pool: pool)
      zipped = K.zip(mask, dict, dict, pool).as(Arrow::DictionaryArray)
      strings.call(zipped).should eq(strings.call(dict))
      zipped.values.length.should eq(size)

      [zipped, mask, mixed, shared, tail, other, dict, other_raw, first_raw].each(&.release)
    end
  end

  it "merges equal values when concatenating or zipping different dictionaries" do
    with_checked_pool do |pool|
      dict = ->(values : Array(String?), keys : Array(Int32?)) do
        Arrow::DictionaryArray.new(
          Arrow::Int32Array.from_nullable(keys, pool: pool),
          Arrow::Utf8ViewArray.from_nullable(values, pool: pool)
        )
      end
      strings = ->(a : Arrow::DictionaryArray) { Array(String?).new(a.length) { |i| a.value_string_at?(i) } }
      long = "a dictionary value that is not inline"
      a = dict.call(["x", nil, long, "x"] of String?, [0, 1, 2, 3, nil] of Int32?)
      b = dict.call([long, "y", "", nil] of String?, [3, 2, 1, 0, nil] of Int32?)
      equal = dict.call(["x", nil, long, "x"] of String?, [2, nil, 0] of Int32?)

      all = K.concat_arrays([a, b, equal] of Arrow::ColumnArray, pool).as(Arrow::DictionaryArray)
      strings.call(all).should eq(["x", nil, long, "x", nil, nil, "", "y", long, nil, long, nil, "x"])
      all.values.length.should eq(6) # the first dictionary, then "y" and ""

      # An equal copy of the dictionary changes neither values nor keys.
      twice = K.concat_arrays([a, equal] of Arrow::ColumnArray, pool).as(Arrow::DictionaryArray)
      twice.values.length.should eq(4)
      twice.keys.to_slice.to_a.should eq([0, 1, 2, 3, 0, 2, 0, 0])

      mask = Arrow::BooleanArray.from_nullable([true, false, nil, false, true], pool: pool)
      zipped = K.zip(mask, a, b, pool).as(Arrow::DictionaryArray)
      strings.call(zipped).should eq(["x", "", "y", long, nil])
      zipped.values.length.should eq(6)

      picked = K.interleave([a, b] of Arrow::ColumnArray, [{1, 2}, {0, 4}, {1, 3}, {0, 2}, {1, 2}], pool).as(Arrow::DictionaryArray)
      strings.call(picked).should eq(["y", nil, long, long, "y"])

      # Few rows of a large dictionary only bring the values they use.
      large = dict.call(Array(String?).new(1000) { |i| "v#{i}" }, [999, nil, 5] of Int32?)
      few = K.concat_arrays([large, b] of Arrow::ColumnArray, pool).as(Arrow::DictionaryArray)
      strings.call(few).should eq(["v999", nil, "v5"] + strings.call(b))
      few.values.length.should eq(6)

      [few, large, picked, zipped, mask, twice, all, equal, b, a].each(&.release)
    end
  end

  it "keeps values that are equal but not identical apart and merges nested values" do
    with_checked_pool do |pool|
      floats = [[0.0, -0.0], [-0.0, Float64::NAN, 0.0]].map do |values|
        Arrow::DictionaryArray.new(
          Arrow::Int32Array.from_values((0...values.size).to_a, pool: pool),
          Arrow::Float64Array.from_values(values, pool: pool)
        ).as(Arrow::ColumnArray)
      end
      all = K.concat_arrays(floats, pool).as(Arrow::DictionaryArray)
      all.keys.to_slice.to_a.should eq([0, 1, 1, 2, 0])

      lists = [[[1, 2], [] of Int32], [[] of Int32, [1], [1, 2]]].map do |rows|
        parts = rows.map { |row| Arrow::Int32Array.from_values(row, pool: pool).as(Arrow::ColumnArray?) }
        list = Arrow::ListArray.from_arrays(pool, parts)
        parts.each(&.try(&.release))
        Arrow::DictionaryArray.new(Arrow::Int32Array.from_values((0...rows.size).to_a, pool: pool), list).as(Arrow::ColumnArray)
      end
      nested = K.concat_arrays(lists, pool).as(Arrow::DictionaryArray)
      nested.keys.to_slice.to_a.should eq([0, 1, 1, 2, 0])
      nested.values.length.should eq(3)

      ([nested, all] + lists + floats).each(&.release)
    end
  end

  it "raises for dictionary keys out of range instead of reading another dictionary" do
    with_checked_pool do |pool|
      make = ->(keys : Array(Int32), values : Array(String)) do
        Arrow::DictionaryArray.new(Arrow::Int32Array.from_values(keys, pool: pool), Arrow::Utf8ViewArray.from_values(values, pool: pool))
      end
      good = make.call([0], ["b"])
      [1, -1, Int32::MAX].each do |key|
        bad = make.call([key], ["a"])
        expect_raises(Arrow::IndexOutOfBoundsError) { K.concat_arrays([bad, good] of Arrow::ColumnArray, pool) }
        mask = Arrow::BooleanArray.from_values([true], pool: pool)
        expect_raises(Arrow::IndexOutOfBoundsError) { K.zip(mask, bad, good, pool) }
        mask.release
        bad.release
      end
      expect_raises(Arrow::IndexOutOfBoundsError) { K.interleave([good] of Arrow::ColumnArray, [{0, 1}], pool) }
      expect_raises(Arrow::IndexOutOfBoundsError) { K.interleave([good] of Arrow::ColumnArray, [{1, 0}], pool) }
      expect_raises(Arrow::IndexOutOfBoundsError) { K.interleave([good] of Arrow::ColumnArray, [{0, -1}], pool) }
      good.release
    end
  end

  it "refuses more rows than an array can hold before allocating any" do
    pool = Arrow::MemoryPool.new(limit_bytes: 4096)
    huge = Arrow::ConstantArray.new(Arrow::Int64Array.from_values([1_i64], pool: pool), Int32::MAX)
    expect_raises(OverflowError, /exceeds Int32::MAX/) do
      Arrow::Kernels.concat_arrays([huge, huge] of Arrow::ColumnArray, pool)
    end
    nulls = Arrow::NullColumnArray.new(Int32::MAX)
    expect_raises(OverflowError, /exceeds Int32::MAX/) do
      Arrow::Kernels.concat_arrays([nulls, nulls] of Arrow::ColumnArray, pool)
    end
    huge.release
    pool.used_bytes.should eq(0)
  end
end
