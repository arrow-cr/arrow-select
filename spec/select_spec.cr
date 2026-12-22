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
end
