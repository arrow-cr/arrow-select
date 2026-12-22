require "arrow-array"
require "./take"

module Arrow
  module Kernels
    extend self

    # Concatenates multiple same-type arrays into a single dense array.
    # For `Utf8ViewArray`/`BinaryViewArray`, remaps out-of-line `buffer_index`
    # slots and retains existing data buffers without copying bytes.
    def concat_arrays(
      arrays : Array(ColumnArray),
      pool : MemoryPool = MemoryPool.default,
    ) : ColumnArray
      raise ArgumentError.new("Cannot concat empty array list") if arrays.empty?
      return arrays[0].retain if arrays.size == 1

      if arrays.any?(&.is_a?(ConstantArray))
        materialized = Array(ColumnArray).new(arrays.size)
        begin
          arrays.each do |a|
            materialized << (a.is_a?(ConstantArray) ? materialize_constant(a, pool) : a.retain)
          end
          return concat_arrays(materialized, pool)
        ensure
          materialized.each(&.release)
        end
      end

      first = arrays[0]
      case first
      when Int8Array       then concat_primitives(arrays, Int8, pool)
      when Int16Array      then concat_primitives(arrays, Int16, pool)
      when Int32Array      then concat_primitives(arrays, Int32, pool)
      when Int64Array      then concat_primitives(arrays, Int64, pool)
      when UInt8Array      then concat_primitives(arrays, UInt8, pool)
      when UInt16Array     then concat_primitives(arrays, UInt16, pool)
      when UInt32Array     then concat_primitives(arrays, UInt32, pool)
      when UInt64Array     then concat_primitives(arrays, UInt64, pool)
      when Float32Array    then concat_primitives(arrays, Float32, pool)
      when Float64Array    then concat_primitives(arrays, Float64, pool)
      when BooleanArray    then concat_booleans(arrays, pool)
      when Utf8ViewArray   then concat_utf8_views(arrays, pool)
      when BinaryViewArray then concat_binary_views(arrays, pool)
      when Decimal128Array then concat_decimal128s(arrays, pool)
      when IntervalArray   then concat_intervals(arrays, pool)
      when NullColumnArray then NullColumnArray.new(arrays.sum(&.length))
      when ListArray       then concat_lists(arrays, pool)
      when StructArray     then concat_structs(arrays, pool)
      when MapArray        then concat_maps(arrays, pool)
      when DictionaryArray then concat_dictionaries(arrays, pool)
      else
        raise UnsupportedError.new("concat_arrays not supported for #{first.class}")
      end
    end

    # Concatenates a non-empty list of `RecordBatch`es into one dense `RecordBatch`.
    # Any filtered batch is compacted first so output has `selection == nil`.
    def concat_batches(
      batches : Array(RecordBatch),
      schema : Schema,
      pool : MemoryPool = MemoryPool.default,
    ) : RecordBatch
      raise ArgumentError.new("Cannot concat empty batch list") if batches.empty?
      if batches.size == 1
        return compact(batches[0], pool)
      end

      any_filtered = batches.any?(&.filtered?)
      dense = any_filtered ? batches.map { |b| b.filtered? ? compact(b, pool) : b.retain } : batches
      begin
        total_rows = dense.sum(&.row_count)
        if schema.empty?
          return RecordBatch.new(schema, [] of ColumnArray, total_rows, nil)
        end

        col_chunks = Array(ColumnArray).new(dense.size)
        cols = Array(ColumnArray).new(schema.size)
        begin
          schema.size.times do |col_idx|
            col_chunks.clear
            dense.each { |b| col_chunks << b[col_idx] }
            cols << concat_arrays(col_chunks, pool)
          end
        rescue ex
          cols.each(&.release)
          raise ex
        end
        out_ops = if dense.any?(&.changelog?)
                    op_chunks = dense.map do |b|
                      if o = b.ops
                        o.retain.as(ColumnArray)
                      else
                        Int8Array.from_values(Array(Int8).new(b.row_count, 1_i8), pool: pool).as(ColumnArray)
                      end
                    end
                    begin
                      concat_arrays(op_chunks, pool).as(Int8Array)
                    ensure
                      op_chunks.each(&.release)
                    end
                  else
                    nil
                  end
        RecordBatch.new(schema, cols, total_rows, nil, out_ops)
      ensure
        dense.each(&.release) if any_filtered
      end
    end

    private def concat_primitives(
      arrays : Array(ColumnArray),
      type : T.class,
      pool : MemoryPool,
    ) : PrimitiveArray(T) forall T
      total_len = arrays.sum(&.length)
      dt = arrays[0].data_type
      out_buf = AlignedBuffer.allocate(total_len.to_i64 * sizeof(T), pool: pool, zero: false)
      out_ptr = out_buf.as_ptr(T)
      has_nulls = arrays.any? { |a| !a.validity.nil? && a.null_count > 0 }
      vb = has_nulls ? ValidityBitmapBuilder.new(total_len, pool: pool) : nil

      begin
        offset = 0
        arrays.each do |raw|
          arr = raw.as(PrimitiveArray(T))
          len = arr.length
          if len > 0
            AlignedLibC.memcpy(
              (out_ptr + offset).as(Void*),
              arr.values_ptr.as(Void*),
              (len.to_i64 * sizeof(T)).to_u64
            )
            if v_builder = vb
              if av = arr.validity
                len.times { |i| v_builder.append(av.valid?(i)) }
              else
                len.times { v_builder.append(true) }
              end
            end
          end
          offset += len
        end

        PrimitiveArray(T).new(out_buf, total_len, vb.try(&.finish), dt)
      rescue ex
        vb.try(&.release)
        out_buf.release
        raise ex
      end
    end

    private def concat_booleans(
      arrays : Array(ColumnArray),
      pool : MemoryPool,
    ) : BooleanArray
      total_len = arrays.sum(&.length)
      words = ValidityBitmap.words_for_bits(total_len)
      val_buf = AlignedBuffer.allocate(words.to_i64 * 8, pool: pool, zero: true)
      val_ptr = val_buf.data_ptr
      has_nulls = arrays.any? { |a| !a.validity.nil? && a.null_count > 0 }
      vb = has_nulls ? ValidityBitmapBuilder.new(total_len, pool: pool) : nil

      begin
        offset = 0
        arrays.each do |raw|
          arr = raw.as(BooleanArray)
          len = arr.length
          av = arr.validity
          len.times do |i|
            pos = offset + i
            if av.nil? || av.valid?(i)
              val_ptr[pos >> 3] |= (1_u8 << (pos & 7)) if arr.values.valid?(i)
              vb.try(&.append(true))
            else
              vb.try(&.append(false))
            end
          end
          offset += len
        end

        BooleanArray.new(ValidityBitmap.new(val_buf, 0, total_len), vb.try(&.finish), total_len)
      rescue ex
        vb.try(&.release)
        val_buf.release
        raise ex
      end
    end

    private def concat_decimal128s(
      arrays : Array(ColumnArray),
      pool : MemoryPool,
    ) : Decimal128Array
      total_len = arrays.sum(&.length)
      dt = arrays[0].data_type
      out_buf = AlignedBuffer.allocate(total_len.to_i64 * Decimal128Array::BYTE_WIDTH, pool: pool, zero: false)
      out_ptr = out_buf.as_ptr(Int128)
      has_nulls = arrays.any? { |a| !a.validity.nil? && a.null_count > 0 }
      vb = has_nulls ? ValidityBitmapBuilder.new(total_len, pool: pool) : nil

      begin
        offset = 0
        arrays.each do |raw|
          arr = raw.as(Decimal128Array)
          len = arr.length
          if len > 0
            AlignedLibC.memcpy(
              (out_ptr + offset).as(Void*),
              arr.values_ptr.as(Void*),
              (len.to_i64 * Decimal128Array::BYTE_WIDTH).to_u64
            )
            if v_builder = vb
              if av = arr.validity
                len.times { |i| v_builder.append(av.valid?(i)) }
              else
                len.times { v_builder.append(true) }
              end
            end
          end
          offset += len
        end
        Decimal128Array.new(out_buf, total_len, vb.try(&.finish), dt)
      rescue ex
        vb.try(&.release)
        out_buf.release
        raise ex
      end
    end

    private def concat_intervals(
      arrays : Array(ColumnArray),
      pool : MemoryPool,
    ) : IntervalArray
      first = arrays[0].as(IntervalArray)
      total_len = arrays.sum(&.length)
      bw = first.byte_width.to_i64
      out_buf = AlignedBuffer.allocate(total_len.to_i64 * bw, pool: pool, zero: false)
      has_nulls = arrays.any? { |a| !a.validity.nil? && a.null_count > 0 }
      vb = has_nulls ? ValidityBitmapBuilder.new(total_len, pool: pool) : nil

      begin
        offset_bytes = 0_i64
        arrays.each do |raw|
          arr = raw.as(IntervalArray)
          len = arr.length
          if len > 0
            chunk_bytes = len.to_i64 * bw
            AlignedLibC.memcpy(
              (out_buf.data_ptr + offset_bytes).as(Void*),
              arr.values.data_ptr.as(Void*),
              chunk_bytes.to_u64
            )
            if v_builder = vb
              if av = arr.validity
                len.times { |i| v_builder.append(av.valid?(i)) }
              else
                len.times { v_builder.append(true) }
              end
            end
            offset_bytes += chunk_bytes
          end
        end
        IntervalArray.new(out_buf, total_len, vb.try(&.finish), first.data_type)
      rescue ex
        vb.try(&.release)
        out_buf.release
        raise ex
      end
    end

    private def concat_utf8_views(
      arrays : Array(ColumnArray),
      pool : MemoryPool,
    ) : Utf8ViewArray
      out_views, data_bufs, total_len, out_valid = concat_view_arrays(arrays, Utf8ViewArray, pool)
      Utf8ViewArray.new(out_views, data_bufs, total_len, out_valid)
    end

    private def concat_binary_views(
      arrays : Array(ColumnArray),
      pool : MemoryPool,
    ) : BinaryViewArray
      out_views, data_bufs, total_len, out_valid = concat_view_arrays(arrays, BinaryViewArray, pool)
      BinaryViewArray.new(out_views, data_bufs, total_len, out_valid)
    end

    private def concat_view_arrays(
      arrays : Array(ColumnArray),
      klass : V.class,
      pool : MemoryPool,
    ) : {AlignedBuffer, Array(AlignedBuffer), Int32, ValidityBitmap?} forall V
      total_len = arrays.sum(&.length)
      total_bufs = 0
      total_data_bytes = 0_i64
      has_nulls = false
      arrays.each do |raw|
        arr = raw.as(V)
        total_bufs += arr.data_buffers.size
        arr.data_buffers.each { |b| total_data_bytes += b.byte_length }
        has_nulls = true if !arr.validity.nil? && arr.null_count > 0
      end

      out_views = AlignedBuffer.allocate(total_len.to_i64 * sizeof(StringView), pool: pool, zero: false)
      out_ptr = out_views.as_ptr(StringView)
      vb = has_nulls ? ValidityBitmapBuilder.new(total_len, pool: pool) : nil

      if total_data_bytes == 0_i64
        begin
          offset = 0
          arrays.each do |raw|
            arr = raw.as(V)
            len = arr.length
            if len > 0
              AlignedLibC.memcpy(
                (out_ptr + offset).as(Void*),
                arr.views_ptr.as(Void*),
                (len.to_i64 * sizeof(StringView)).to_u64
              )
              if v_builder = vb
                if av = arr.validity
                  len.times { |i| v_builder.append(av.valid?(i)) }
                else
                  len.times { v_builder.append(true) }
                end
              end
            end
            offset += len
          end
          return {out_views, [] of AlignedBuffer, total_len, vb.try(&.finish)}
        rescue ex
          vb.try(&.release)
          out_views.release
          raise ex
        end
      end

      if total_bufs > 4 && total_data_bytes <= Int32::MAX
        packed_data = begin
          AlignedBuffer.allocate(total_data_bytes, pool: pool, zero: false)
        rescue ex
          vb.try(&.release)
          out_views.release
          raise ex
        end

        begin
          packed_ptr = packed_data.data_ptr
          data_pos = 0_i64
          offset = 0
          buf_offsets = [] of Int32

          arrays.each do |raw|
            arr = raw.as(V)
            len = arr.length
            dbufs = arr.data_buffers
            src_ptr = arr.views_ptr

            if dbufs.empty?
              if len > 0
                AlignedLibC.memcpy(
                  (out_ptr + offset).as(Void*),
                  src_ptr.as(Void*),
                  (len.to_i64 * sizeof(StringView)).to_u64
                )
              end
            elsif dbufs.size == 1
              base_off = data_pos.to_i32
              b0 = dbufs[0]
              blen = b0.byte_length
              if blen > 0
                AlignedLibC.memcpy((packed_ptr + data_pos).as(Void*), b0.data_ptr.as(Void*), blen.to_u64)
                data_pos += blen
              end
              if base_off == 0
                AlignedLibC.memcpy(
                  (out_ptr + offset).as(Void*),
                  src_ptr.as(Void*),
                  (len.to_i64 * sizeof(StringView)).to_u64
                ) if len > 0
              else
                dst_chunk = out_ptr + offset
                len.times do |i|
                  v = src_ptr[i]
                  if v.length > StringView::INLINE_MAX_LEN
                    dst_chunk[i] = StringView.new(v.length, v.prefix, 0, v.buffer_offset + base_off)
                  else
                    dst_chunk[i] = v
                  end
                end
              end
            else
              buf_offsets.clear
              dbufs.each do |b|
                buf_offsets << data_pos.to_i32
                blen = b.byte_length
                if blen > 0
                  AlignedLibC.memcpy((packed_ptr + data_pos).as(Void*), b.data_ptr.as(Void*), blen.to_u64)
                  data_pos += blen
                end
              end
              bo_ptr = buf_offsets.to_unsafe
              dst_chunk = out_ptr + offset
              len.times do |i|
                v = src_ptr[i]
                if v.length > StringView::INLINE_MAX_LEN
                  dst_chunk[i] = StringView.new(v.length, v.prefix, 0, v.buffer_offset + bo_ptr[v.buffer_index])
                else
                  dst_chunk[i] = v
                end
              end
            end

            if v_builder = vb
              if av = arr.validity
                len.times { |i| v_builder.append(av.valid?(i)) }
              else
                len.times { v_builder.append(true) }
              end
            end
            offset += len
          end

          return {out_views, [packed_data], total_len, vb.try(&.finish)}
        rescue ex
          packed_data.release
          vb.try(&.release)
          out_views.release
          raise ex
        end
      end

      all_data = Array(AlignedBuffer).new(total_bufs)
      begin
        offset = 0
        arrays.each do |raw|
          arr = raw.as(V)
          buf_base = all_data.size
          arr.data_buffers.each { |b| all_data << b.retain }

          len = arr.length
          src_ptr = arr.views_ptr
          if buf_base == 0 || arr.data_buffers.empty?
            if len > 0
              AlignedLibC.memcpy(
                (out_ptr + offset).as(Void*),
                src_ptr.as(Void*),
                (len.to_i64 * sizeof(StringView)).to_u64
              )
            end
          else
            dst_chunk = out_ptr + offset
            len.times do |i|
              v = src_ptr[i]
              if v.length > StringView::INLINE_MAX_LEN
                dst_chunk[i] = StringView.new(v.length, v.prefix, v.buffer_index + buf_base, v.buffer_offset)
              else
                dst_chunk[i] = v
              end
            end
          end

          if v_builder = vb
            if av = arr.validity
              len.times { |i| v_builder.append(av.valid?(i)) }
            else
              len.times { v_builder.append(true) }
            end
          end
          offset += len
        end

        {out_views, all_data, total_len, vb.try(&.finish)}
      rescue ex
        all_data.each(&.release)
        vb.try(&.release)
        out_views.release
        raise ex
      end
    end

    private def concat_lists(
      arrays : Array(ColumnArray),
      pool : MemoryPool,
    ) : ListArray
      total_len = arrays.sum(&.length)
      dt = arrays[0].data_type
      builder = ListArrayBuilder.new(total_len, pool: pool)
      val_slices = [] of ColumnArray
      begin
        arrays.each do |raw|
          arr = raw.as(ListArray)
          next if arr.length == 0
          first_off, _ = arr.value_range(0)
          _, last_off = arr.value_range(arr.length - 1)
          arr.length.times do |i|
            if arr.null?(i)
              builder.append_null
            else
              s, e = arr.value_range(i)
              builder.append_list(e - s)
            end
          end
          if last_off > first_off
            val_slices << arr.values.slice(first_off, last_off - first_off)
          end
        end

        values = if val_slices.empty?
                   arrays[0].as(ListArray).values.slice(0, 0)
                 else
                   concat_arrays(val_slices, pool)
                 end
        begin
          builder.finish(values, dt)
        rescue ex
          values.release
          raise ex
        end
      rescue ex
        builder.release
        raise ex
      ensure
        val_slices.each(&.release)
      end
    end

    private def concat_maps(
      arrays : Array(ColumnArray),
      pool : MemoryPool,
    ) : MapArray
      total_len = arrays.sum(&.length)
      dt = arrays[0].data_type
      builder = MapArrayBuilder.new(total_len, pool: pool)
      entry_slices = [] of ColumnArray
      begin
        arrays.each do |raw|
          arr = raw.as(MapArray)
          next if arr.length == 0
          first_off, _ = arr.entry_range(0)
          _, last_off = arr.entry_range(arr.length - 1)
          arr.length.times do |i|
            if arr.null?(i)
              builder.append_null
            else
              s, e = arr.entry_range(i)
              builder.append_map(e - s)
            end
          end
          if last_off > first_off
            entry_slices << arr.entries.slice(first_off, last_off - first_off)
          end
        end

        entries = if entry_slices.empty?
                    arrays[0].as(MapArray).entries.slice(0, 0)
                  else
                    concat_arrays(entry_slices, pool).as(StructArray)
                  end
        begin
          builder.finish(entries, dt)
        rescue ex
          entries.release
          raise ex
        end
      rescue ex
        builder.release
        raise ex
      ensure
        entry_slices.each(&.release)
      end
    end

    private def concat_structs(
      arrays : Array(ColumnArray),
      pool : MemoryPool,
    ) : StructArray
      first = arrays[0].as(StructArray)
      total_len = arrays.sum(&.length)
      has_nulls = arrays.any? { |a| !a.validity.nil? && a.null_count > 0 }
      out_valid = if has_nulls
                    vb = ValidityBitmapBuilder.new(total_len, pool: pool)
                    arrays.each do |raw|
                      av = raw.validity
                      raw.length.times { |i| vb.append(av.nil? || av.valid?(i)) }
                    end
                    vb.finish
                  else
                    nil
                  end
      new_children = Array(ColumnArray).new(first.children.size)
      begin
        first.children.size.times do |ci|
          child_chunks = arrays.map { |a| a.as(StructArray).children[ci] }
          new_children << concat_arrays(child_chunks, pool)
        end
        StructArray.new(first.field_names.dup, new_children, total_len, out_valid, first.data_type)
      rescue ex
        new_children.each(&.release)
        out_valid.try(&.release)
        raise ex
      end
    end

    private def concat_dictionaries(
      arrays : Array(ColumnArray),
      pool : MemoryPool,
    ) : DictionaryArray
      first = arrays[0].as(DictionaryArray)
      total_len = arrays.sum(&.length)
      val_chunks = arrays.map { |a| a.as(DictionaryArray).values }
      merged_vals = concat_arrays(val_chunks, pool)

      keys_buf = begin
        AlignedBuffer.allocate(total_len.to_i64 * sizeof(Int32), pool: pool, zero: true)
      rescue ex
        merged_vals.release
        raise ex
      end
      has_nulls = arrays.any? { |a| !a.validity.nil? && a.null_count > 0 }
      vb = has_nulls ? ValidityBitmapBuilder.new(total_len, pool: pool) : nil

      begin
        out_kptr = keys_buf.as_ptr(Int32)
        row_off = 0
        dict_off = 0_i32
        arrays.each do |raw|
          arr = raw.as(DictionaryArray)
          len = arr.length
          src_kptr = arr.keys.values_ptr
          av = arr.validity
          len.times do |i|
            if av.nil? || av.valid?(i)
              out_kptr[row_off + i] = src_kptr[i] + dict_off
              vb.try(&.append(true))
            else
              out_kptr[row_off + i] = 0_i32
              vb.try(&.append(false))
            end
          end
          row_off += len
          dict_off += arr.values.length
        end

        keys_arr = Int32Array.new(keys_buf, total_len, nil)
        DictionaryArray.new(keys_arr, merged_vals, vb.try(&.finish), first.data_type)
      rescue ex
        vb.try(&.release)
        keys_buf.release
        merged_vals.release
        raise ex
      end
    end
  end
end

module Arrow
  class ListArray
    # Builds a `ListArray` from an array of optional per-row `ColumnArray`s.
    # Does not consume `arrays`; callers remain responsible for releasing inputs.
    def self.from_arrays(
      pool : MemoryPool,
      arrays : Array(ColumnArray?),
      element_type : DataType? = nil,
    ) : ListArray
      non_nil = [] of ColumnArray
      builder = ListArrayBuilder.new(arrays.size, pool: pool)
      begin
        arrays.each do |arr|
          if arr.nil?
            builder.append_null
          else
            builder.append_list(arr.length)
            non_nil << arr
          end
        end

        values = if non_nil.empty?
                   dt = element_type || DataType.int64
                   Arrow.empty_array(dt, pool)
                 else
                   Kernels.concat_arrays(non_nil, pool)
                 end
        begin
          builder.finish(values)
        rescue ex
          values.release
          raise ex
        end
      rescue ex
        builder.release
        raise ex
      end
    end
  end
end
