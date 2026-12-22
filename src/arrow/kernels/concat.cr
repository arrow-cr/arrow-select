require "arrow-array"
require "./take"

module Arrow
  module Kernels
    extend self

    # Concatenates multiple same-type arrays into a single dense array.
    # For `Utf8ViewArray`/`BinaryViewArray`, remaps out-of-line `buffer_index`
    # slots, deduplicates shared data buffers, and compacts dead data buffers.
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
      when NullColumnArray
        arrays.each do |raw|
          unless raw.is_a?(NullColumnArray)
            raise TypeError.new("concat_arrays type mismatch: expected Null, got #{raw.data_type}")
          end
        end
        NullColumnArray.new(sum_lengths_checked(arrays))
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
      dense = Array(RecordBatch).new(batches.size)
      begin
        if any_filtered
          batches.each { |b| dense << (b.filtered? ? compact(b, pool) : b.retain) }
        else
          batches.each { |b| dense << b }
        end

        total_rows_i64 = 0_i64
        dense.each { |b| total_rows_i64 += b.row_count.to_i64 }
        raise OverflowError.new("concat_batches row count #{total_rows_i64} exceeds Int32::MAX") if total_rows_i64 > Int32::MAX
        total_rows = total_rows_i64.to_i32

        if schema.empty?
          return RecordBatch.new(schema, [] of ColumnArray, total_rows, nil)
        end

        col_chunks = Array(ColumnArray).new(dense.size)
        cols = Array(ColumnArray).new(schema.size)
        out_ops : Int8Array? = nil
        begin
          schema.size.times do |col_idx|
            col_chunks.clear
            dense.each { |b| col_chunks << b[col_idx] }
            cols << concat_arrays(col_chunks, pool)
          end

          if dense.any?(&.changelog?)
            op_chunks = Array(ColumnArray).new(dense.size)
            begin
              dense.each do |b|
                if o = b.ops
                  op_chunks << o.retain
                else
                  op_chunks << Int8Array.from_values(Array(Int8).new(b.row_count, 1_i8), pool: pool)
                end
              end
              out_ops = concat_arrays(op_chunks, pool).as(Int8Array)
            ensure
              op_chunks.each(&.release)
            end
          end

          RecordBatch.new(schema, cols, total_rows, nil, out_ops)
        rescue ex
          out_ops.try(&.release)
          cols.each(&.release)
          raise ex
        end
      ensure
        dense.each(&.release) if any_filtered
      end
    end

    private def sum_lengths_checked(arrays : Array(ColumnArray)) : Int32
      total = 0_i64
      arrays.each { |a| total += a.length.to_i64 }
      raise OverflowError.new("concat_arrays total length #{total} exceeds Int32::MAX") if total > Int32::MAX
      total.to_i32
    end

    private def concat_primitives(
      arrays : Array(ColumnArray),
      type : T.class,
      pool : MemoryPool,
    ) : PrimitiveArray(T) forall T
      dt = arrays[0].data_type
      arrays.each do |raw|
        unless raw.is_a?(PrimitiveArray(T)) && raw.data_type == dt
          raise TypeError.new("concat_arrays type mismatch: expected #{dt}, got #{raw.data_type}")
        end
      end

      total_len = sum_lengths_checked(arrays)
      out_buf = AlignedBuffer.allocate(total_len.to_i64 * sizeof(T).to_i64, pool: pool, zero: false)
      out_ptr = out_buf.as_ptr(T)
      has_nulls = arrays.any? { |a| !a.validity.nil? && a.null_count > 0 }
      vb : ValidityBitmapBuilder? = nil
      out_valid : ValidityBitmap? = nil

      begin
        vb = ValidityBitmapBuilder.new(total_len, pool: pool) if has_nulls
        offset = 0
        arrays.each do |raw|
          arr = raw.as(PrimitiveArray(T))
          len = arr.length
          if len > 0
            AlignedLibC.memcpy(
              (out_ptr + offset).as(Void*),
              arr.values_ptr.as(Void*),
              (len.to_i64 * sizeof(T).to_i64).to_u64
            )
            if v_builder = vb
              if av = arr.validity
                v_builder.append_bitmap(av)
              else
                v_builder.append_valid_run(len)
              end
            end
          end
          offset += len
        end

        out_valid = vb.try(&.finish)
        PrimitiveArray(T).new(out_buf, total_len, out_valid, dt)
      rescue ex
        out_valid.try(&.release)
        vb.try(&.release)
        out_buf.release
        raise ex
      end
    end

    private def concat_booleans(
      arrays : Array(ColumnArray),
      pool : MemoryPool,
    ) : BooleanArray
      arrays.each do |raw|
        unless raw.is_a?(BooleanArray)
          raise TypeError.new("concat_arrays type mismatch: expected Boolean, got #{raw.data_type}")
        end
      end

      total_len = sum_lengths_checked(arrays)
      words = ValidityBitmap.words_for_bits(total_len)
      val_buf = AlignedBuffer.allocate(words.to_i64 * 8_i64, pool: pool, zero: true)
      val_ptr = val_buf.data_ptr
      val_byte_len = val_buf.byte_length
      has_nulls = arrays.any? { |a| !a.validity.nil? && a.null_count > 0 }
      vb : ValidityBitmapBuilder? = nil
      out_valid : ValidityBitmap? = nil
      val_bm : ValidityBitmap? = nil

      begin
        vb = ValidityBitmapBuilder.new(total_len, pool: pool) if has_nulls
        offset = 0_i64
        arrays.each do |raw|
          arr = raw.as(BooleanArray)
          len = arr.length
          next if len == 0

          av = arr.validity
          src_val_ptr = arr.values.buffer.data_ptr
          src_val_len = arr.values.buffer.byte_length
          src_val_off = arr.values.bit_offset.to_i64

          if av
            src_valid_ptr = av.buffer.data_ptr
            src_valid_len = av.buffer.byte_length
            src_valid_off = av.bit_offset.to_i64
            rem_bits = len
            src_pos = 0_i64
            dst_bit = offset
            while rem_bits > 0
              take = rem_bits < 64 ? rem_bits : 64
              w = ValidityBitmap.read_word_at(src_val_ptr, src_val_len, src_val_off + src_pos) &
                  ValidityBitmap.read_word_at(src_valid_ptr, src_valid_len, src_valid_off + src_pos)
              w &= (1_u64 << take) - 1_u64 if take < 64
              blit_bits_at(val_ptr, val_byte_len, dst_bit, w, take)
              src_pos += take.to_i64
              dst_bit += take.to_i64
              rem_bits -= take
            end
          else
            rem_bits = len
            src_pos = 0_i64
            dst_bit = offset
            while rem_bits > 0
              take = rem_bits < 64 ? rem_bits : 64
              w = ValidityBitmap.read_word_at(src_val_ptr, src_val_len, src_val_off + src_pos)
              w &= (1_u64 << take) - 1_u64 if take < 64
              blit_bits_at(val_ptr, val_byte_len, dst_bit, w, take)
              src_pos += take.to_i64
              dst_bit += take.to_i64
              rem_bits -= take
            end
          end

          if v_builder = vb
            if av
              v_builder.append_bitmap(av)
            else
              v_builder.append_valid_run(len)
            end
          end
          offset += len.to_i64
        end

        out_valid = vb.try(&.finish)
        val_bm = ValidityBitmap.new(val_buf, 0, total_len)
        BooleanArray.new(val_bm, out_valid, total_len)
      rescue ex
        out_valid.try(&.release)
        vb.try(&.release)
        if bm = val_bm
          bm.release
        else
          val_buf.release
        end
        raise ex
      end
    end

    @[AlwaysInline]
    private def blit_bits_at(
      dst_ptr : Pointer(UInt8),
      dst_byte_len : Int64,
      dst_bit : Int64,
      word : UInt64,
      take : Int32,
    ) : Nil
      dst_byte = dst_bit >> 3
      dst_shift = (dst_bit & 7_i64).to_i32

      if dst_shift == 0 && dst_byte + 8_i64 <= dst_byte_len
        cur = 0_u64
        Intrinsics.memcpy(pointerof(cur).as(Void*), (dst_ptr + dst_byte).as(Void*), 8_u64, false)
        cur |= word
        Intrinsics.memcpy((dst_ptr + dst_byte).as(Void*), pointerof(cur).as(Void*), 8_u64, false)
      elsif dst_shift != 0 && dst_byte + 9_i64 <= dst_byte_len
        cur = 0_u64
        Intrinsics.memcpy(pointerof(cur).as(Void*), (dst_ptr + dst_byte).as(Void*), 8_u64, false)
        cur |= (word << dst_shift)
        Intrinsics.memcpy((dst_ptr + dst_byte).as(Void*), pointerof(cur).as(Void*), 8_u64, false)
        dst_ptr[dst_byte + 8_i64] |= (word >> (64 - dst_shift)).to_u8
      else
        lo_shifted = word << dst_shift
        hi_shifted = dst_shift == 0 ? 0_u64 : (word >> (64 - dst_shift))
        bytes_to_write = (dst_shift + take + 7) >> 3
        bytes_to_write.times do |bi|
          byte_val = bi < 8 ? ((lo_shifted >> (bi << 3)) & 0xFF_u64).to_u8 : (hi_shifted & 0xFF_u64).to_u8
          dst_ptr[dst_byte + bi] |= byte_val
        end
      end
    end

    private def concat_decimal128s(
      arrays : Array(ColumnArray),
      pool : MemoryPool,
    ) : Decimal128Array
      dt = arrays[0].data_type
      arrays.each do |raw|
        unless raw.is_a?(Decimal128Array) && raw.data_type == dt
          raise TypeError.new("concat_arrays type mismatch: expected #{dt}, got #{raw.data_type}")
        end
      end

      total_len = sum_lengths_checked(arrays)
      out_buf = AlignedBuffer.allocate(total_len.to_i64 * Decimal128Array::BYTE_WIDTH, pool: pool, zero: false)
      out_ptr = out_buf.as_ptr(Int128)
      has_nulls = arrays.any? { |a| !a.validity.nil? && a.null_count > 0 }
      vb : ValidityBitmapBuilder? = nil
      out_valid : ValidityBitmap? = nil

      begin
        vb = ValidityBitmapBuilder.new(total_len, pool: pool) if has_nulls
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
                v_builder.append_bitmap(av)
              else
                v_builder.append_valid_run(len)
              end
            end
          end
          offset += len
        end
        out_valid = vb.try(&.finish)
        Decimal128Array.new(out_buf, total_len, out_valid, dt)
      rescue ex
        out_valid.try(&.release)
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
      dt = first.data_type
      arrays.each do |raw|
        unless raw.is_a?(IntervalArray) && raw.data_type == dt
          raise TypeError.new("concat_arrays type mismatch: expected #{dt}, got #{raw.data_type}")
        end
      end

      total_len = sum_lengths_checked(arrays)
      bw = first.byte_width.to_i64
      out_buf = AlignedBuffer.allocate(total_len.to_i64 * bw, pool: pool, zero: false)
      has_nulls = arrays.any? { |a| !a.validity.nil? && a.null_count > 0 }
      vb : ValidityBitmapBuilder? = nil
      out_valid : ValidityBitmap? = nil

      begin
        vb = ValidityBitmapBuilder.new(total_len, pool: pool) if has_nulls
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
                v_builder.append_bitmap(av)
              else
                v_builder.append_valid_run(len)
              end
            end
            offset_bytes += chunk_bytes
          end
        end
        out_valid = vb.try(&.finish)
        IntervalArray.new(out_buf, total_len, out_valid, dt)
      rescue ex
        out_valid.try(&.release)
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
      begin
        Utf8ViewArray.new(out_views, data_bufs, total_len, out_valid)
      rescue ex
        out_valid.try(&.release)
        data_bufs.each(&.release)
        out_views.release
        raise ex
      end
    end

    private def concat_binary_views(
      arrays : Array(ColumnArray),
      pool : MemoryPool,
    ) : BinaryViewArray
      out_views, data_bufs, total_len, out_valid = concat_view_arrays(arrays, BinaryViewArray, pool)
      begin
        BinaryViewArray.new(out_views, data_bufs, total_len, out_valid)
      rescue ex
        out_valid.try(&.release)
        data_bufs.each(&.release)
        out_views.release
        raise ex
      end
    end

    private def concat_view_arrays(
      arrays : Array(ColumnArray),
      klass : V.class,
      pool : MemoryPool,
    ) : {AlignedBuffer, Array(AlignedBuffer), Int32, ValidityBitmap?} forall V
      dt = arrays[0].data_type
      arrays.each do |raw|
        unless raw.is_a?(V)
          raise TypeError.new("concat_arrays type mismatch: expected #{dt}, got #{raw.data_type}")
        end
      end

      total_len = sum_lengths_checked(arrays)
      if total_len == 0
        empty_views = AlignedBuffer.allocate(0_i64, pool: pool, zero: false)
        return {empty_views, [] of AlignedBuffer, 0, nil}
      end

      has_nulls = false
      live_outline_bytes = 0_i64
      # Deduplicate referenced data buffers by {allocation.object_id, byte_offset, byte_length}
      dedup_map = Hash({UInt64, Int64, Int64}, Int32).new
      dedup_bufs = [] of AlignedBuffer
      dedup_total_bytes = 0_i64
      chunk_remaps = Array(Array(Int32)).new(arrays.size)

      arrays.each do |raw|
        arr = raw.as(V)
        len = arr.length
        av = arr.validity
        chunk_has_nulls = !av.nil? && av.null_count > 0
        has_nulls = true if chunk_has_nulls

        dbufs = arr.data_buffers
        remap = Array(Int32).new(dbufs.size, -1)
        if len > 0 && !dbufs.empty?
          src_ptr = arr.views_ptr
          len.times do |i|
            next if av && av.null?(i)
            v = src_ptr[i]
            if v.length > StringView::INLINE_MAX_LEN
              live_outline_bytes += v.length.to_i64
              bi = v.buffer_index
              if bi < 0 || bi >= dbufs.size
                raise IndexOutOfBoundsError.new("StringView buffer_index #{bi} out of bounds for #{dbufs.size} data buffers")
              end
              if remap[bi] == -1
                b = dbufs[bi]
                key = {b.allocation.object_id, b.byte_offset, b.byte_length}
                if existing = dedup_map[key]?
                  remap[bi] = existing
                else
                  new_idx = dedup_bufs.size
                  dedup_map[key] = new_idx
                  dedup_bufs << b
                  dedup_total_bytes += b.byte_length
                  remap[bi] = new_idx
                end
              end
            end
          end
        end
        chunk_remaps << remap
      end

      out_views = AlignedBuffer.allocate(total_len.to_i64 * sizeof(StringView).to_i64, pool: pool, zero: false)
      out_ptr = out_views.as_ptr(StringView)
      vb : ValidityBitmapBuilder? = nil
      out_valid : ValidityBitmap? = nil

      begin
        vb = ValidityBitmapBuilder.new(total_len, pool: pool) if has_nulls

        # Case 1: No live outline strings at all -> empty data_buffers
        if live_outline_bytes == 0_i64
          offset = 0
          arrays.each do |raw|
            arr = raw.as(V)
            len = arr.length
            if len > 0
              av = arr.validity
              src_ptr = arr.views_ptr
              if av && av.null_count > 0
                dst_chunk = out_ptr + offset
                len.times do |i|
                  dst_chunk[i] = av.valid?(i) ? src_ptr[i] : StringView.new
                end
              else
                AlignedLibC.memcpy(
                  (out_ptr + offset).as(Void*),
                  src_ptr.as(Void*),
                  (len.to_i64 * sizeof(StringView).to_i64).to_u64
                )
              end
              if v_builder = vb
                if av
                  v_builder.append_bitmap(av)
                else
                  v_builder.append_valid_run(len)
                end
              end
            end
            offset += len
          end
          out_valid = vb.try(&.finish)
          return {out_views, [] of AlignedBuffer, total_len, out_valid}
        end

        # Case 2: Compact live outline strings when live bytes < 50% of retained buffer bytes,
        # OR when packing > 4 buffers and live_outline_bytes < dedup_total_bytes.
        should_compact_live = live_outline_bytes <= Int32::MAX &&
                              (live_outline_bytes * 2_i64 < dedup_total_bytes ||
                               (dedup_bufs.size > 4 && live_outline_bytes < dedup_total_bytes))
        if should_compact_live
          packed_data = AlignedBuffer.allocate(live_outline_bytes, pool: pool, zero: false)
          begin
            packed_ptr = packed_data.data_ptr
            data_pos = 0_i64
            offset = 0
            arrays.each do |raw|
              arr = raw.as(V)
              len = arr.length
              next if len == 0
              av = arr.validity
              src_ptr = arr.views_ptr
              dbufs = arr.data_buffers
              dst_chunk = out_ptr + offset

              if av && av.null_count > 0
                len.times do |i|
                  if av.null?(i)
                    dst_chunk[i] = StringView.new
                  else
                    v = src_ptr[i]
                    if v.length > StringView::INLINE_MAX_LEN
                      b = dbufs.to_unsafe[v.buffer_index]
                      AlignedLibC.memcpy((packed_ptr + data_pos).as(Void*), (b.data_ptr + v.buffer_offset).as(Void*), v.length.to_u64)
                      dst_chunk[i] = StringView.new(v.length, v.prefix, 0, data_pos.to_i32)
                      data_pos += v.length.to_i64
                    else
                      dst_chunk[i] = v
                    end
                  end
                end
              else
                len.times do |i|
                  v = src_ptr[i]
                  if v.length > StringView::INLINE_MAX_LEN
                    b = dbufs.to_unsafe[v.buffer_index]
                    AlignedLibC.memcpy((packed_ptr + data_pos).as(Void*), (b.data_ptr + v.buffer_offset).as(Void*), v.length.to_u64)
                    dst_chunk[i] = StringView.new(v.length, v.prefix, 0, data_pos.to_i32)
                    data_pos += v.length.to_i64
                  else
                    dst_chunk[i] = v
                  end
                end
              end

              if v_builder = vb
                if av
                  v_builder.append_bitmap(av)
                else
                  v_builder.append_valid_run(len)
                end
              end
              offset += len
            end

            out_valid = vb.try(&.finish)
            return {out_views, [packed_data], total_len, out_valid}
          rescue ex
            packed_data.release
            raise ex
          end
        end

        # Case 3: Pack > 4 deduplicated buffers into one contiguous buffer (when whole-buffer size <= live bytes)
        if dedup_bufs.size > 4 && dedup_total_bytes <= Int32::MAX
          packed_data = AlignedBuffer.allocate(dedup_total_bytes, pool: pool, zero: false)
          begin
            packed_ptr = packed_data.data_ptr
            dedup_offsets = Array(Int32).new(dedup_bufs.size)
            data_pos = 0_i64
            dedup_bufs.each do |b|
              dedup_offsets << data_pos.to_i32
              blen = b.byte_length
              if blen > 0
                AlignedLibC.memcpy((packed_ptr + data_pos).as(Void*), b.data_ptr.as(Void*), blen.to_u64)
                data_pos += blen
              end
            end
            do_ptr = dedup_offsets.to_unsafe

            offset = 0
            arrays.each_with_index do |raw, ci|
              arr = raw.as(V)
              len = arr.length
              next if len == 0
              av = arr.validity
              src_ptr = arr.views_ptr
              remap = chunk_remaps[ci]
              remap_ptr = remap.to_unsafe
              dst_chunk = out_ptr + offset

              if av && av.null_count > 0
                len.times do |i|
                  if av.null?(i)
                    dst_chunk[i] = StringView.new
                  else
                    v = src_ptr[i]
                    if v.length > StringView::INLINE_MAX_LEN
                      dst_chunk[i] = StringView.new(v.length, v.prefix, 0, v.buffer_offset + do_ptr[remap_ptr[v.buffer_index]])
                    else
                      dst_chunk[i] = v
                    end
                  end
                end
              elsif remap.empty?
                AlignedLibC.memcpy(dst_chunk.as(Void*), src_ptr.as(Void*), (len.to_i64 * sizeof(StringView).to_i64).to_u64)
              else
                len.times do |i|
                  v = src_ptr[i]
                  if v.length > StringView::INLINE_MAX_LEN
                    dst_chunk[i] = StringView.new(v.length, v.prefix, 0, v.buffer_offset + do_ptr[remap_ptr[v.buffer_index]])
                  else
                    dst_chunk[i] = v
                  end
                end
              end

              if v_builder = vb
                if av
                  v_builder.append_bitmap(av)
                else
                  v_builder.append_valid_run(len)
                end
              end
              offset += len
            end

            out_valid = vb.try(&.finish)
            return {out_views, [packed_data], total_len, out_valid}
          rescue ex
            packed_data.release
            raise ex
          end
        end

        # Case 4: Zero-copy retain of deduplicated buffers
        all_data = Array(AlignedBuffer).new(dedup_bufs.size)
        begin
          dedup_bufs.each { |b| all_data << b.retain }

          offset = 0
          arrays.each_with_index do |raw, ci|
            arr = raw.as(V)
            len = arr.length
            next if len == 0
            av = arr.validity
            src_ptr = arr.views_ptr
            remap = chunk_remaps[ci]
            remap_ptr = remap.to_unsafe
            dst_chunk = out_ptr + offset

            identity = true
            remap.each_with_index do |mapped, idx|
              if mapped != -1 && mapped != idx
                identity = false
                break
              end
            end

            if av && av.null_count > 0
              len.times do |i|
                if av.null?(i)
                  dst_chunk[i] = StringView.new
                else
                  v = src_ptr[i]
                  if v.length > StringView::INLINE_MAX_LEN
                    dst_chunk[i] = StringView.new(v.length, v.prefix, remap_ptr[v.buffer_index], v.buffer_offset)
                  else
                    dst_chunk[i] = v
                  end
                end
              end
            elsif identity || remap.empty?
              AlignedLibC.memcpy(dst_chunk.as(Void*), src_ptr.as(Void*), (len.to_i64 * sizeof(StringView).to_i64).to_u64)
            else
              len.times do |i|
                v = src_ptr[i]
                if v.length > StringView::INLINE_MAX_LEN
                  dst_chunk[i] = StringView.new(v.length, v.prefix, remap_ptr[v.buffer_index], v.buffer_offset)
                else
                  dst_chunk[i] = v
                end
              end
            end

            if v_builder = vb
              if av
                v_builder.append_bitmap(av)
              else
                v_builder.append_valid_run(len)
              end
            end
            offset += len
          end

          out_valid = vb.try(&.finish)
          {out_views, all_data, total_len, out_valid}
        rescue ex
          all_data.each(&.release)
          raise ex
        end
      rescue ex
        out_valid.try(&.release)
        vb.try(&.release)
        out_views.release
        raise ex
      end
    end

    private def concat_lists(
      arrays : Array(ColumnArray),
      pool : MemoryPool,
    ) : ListArray
      dt = arrays[0].data_type
      arrays.each do |raw|
        unless raw.is_a?(ListArray) && raw.data_type == dt
          raise TypeError.new("concat_arrays type mismatch: expected #{dt}, got #{raw.data_type}")
        end
      end

      total_len = sum_lengths_checked(arrays)
      builder = ListArrayBuilder.new(total_len, pool: pool)
      val_slices = [] of ColumnArray
      begin
        arrays.each do |raw|
          arr = raw.as(ListArray)
          len = arr.length
          next if len == 0
          off_ptr = arr.offsets_ptr
          first_off = off_ptr[0]
          last_off = off_ptr[len]
          has_nonempty_null = false

          len.times do |i|
            s = off_ptr[i]
            e = off_ptr[i + 1]
            if arr.null?(i)
              builder.append_null
              has_nonempty_null = true if e > s
            else
              builder.append_list(e - s)
            end
          end

          if !has_nonempty_null
            if last_off > first_off
              val_slices << arr.values.slice(first_off, last_off - first_off)
            end
          else
            # Gather contiguous valid child runs so null rows with non-empty spans
            # never desync offsets of subsequent valid rows.
            run_start = -1
            run_end = -1
            len.times do |i|
              next if arr.null?(i)
              s = off_ptr[i]
              e = off_ptr[i + 1]
              next if e == s
              if run_start == -1
                run_start = s
                run_end = e
              elsif s == run_end
                run_end = e
              else
                val_slices << arr.values.slice(run_start, run_end - run_start)
                run_start = s
                run_end = e
              end
            end
            if run_start != -1 && run_end > run_start
              val_slices << arr.values.slice(run_start, run_end - run_start)
            end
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
      dt = arrays[0].data_type
      arrays.each do |raw|
        unless raw.is_a?(MapArray) && raw.data_type == dt
          raise TypeError.new("concat_arrays type mismatch: expected #{dt}, got #{raw.data_type}")
        end
      end

      total_len = sum_lengths_checked(arrays)
      builder = MapArrayBuilder.new(total_len, pool: pool)
      entry_slices = [] of ColumnArray
      begin
        arrays.each do |raw|
          arr = raw.as(MapArray)
          len = arr.length
          next if len == 0
          off_ptr = arr.offsets_ptr
          first_off = off_ptr[0]
          last_off = off_ptr[len]
          has_nonempty_null = false

          len.times do |i|
            s = off_ptr[i]
            e = off_ptr[i + 1]
            if arr.null?(i)
              builder.append_null
              has_nonempty_null = true if e > s
            else
              builder.append_map(e - s)
            end
          end

          if !has_nonempty_null
            if last_off > first_off
              entry_slices << arr.entries.slice(first_off, last_off - first_off)
            end
          else
            run_start = -1
            run_end = -1
            len.times do |i|
              next if arr.null?(i)
              s = off_ptr[i]
              e = off_ptr[i + 1]
              next if e == s
              if run_start == -1
                run_start = s
                run_end = e
              elsif s == run_end
                run_end = e
              else
                entry_slices << arr.entries.slice(run_start, run_end - run_start)
                run_start = s
                run_end = e
              end
            end
            if run_start != -1 && run_end > run_start
              entry_slices << arr.entries.slice(run_start, run_end - run_start)
            end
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
      dt = first.data_type
      arrays.each do |raw|
        unless raw.is_a?(StructArray) && raw.data_type == dt
          raise TypeError.new("concat_arrays type mismatch: expected #{dt}, got #{raw.data_type}")
        end
      end

      total_len = sum_lengths_checked(arrays)
      has_nulls = arrays.any? { |a| !a.validity.nil? && a.null_count > 0 }
      vb : ValidityBitmapBuilder? = nil
      out_valid : ValidityBitmap? = nil
      new_children = Array(ColumnArray).new(first.children.size)

      begin
        if has_nulls
          vb = ValidityBitmapBuilder.new(total_len, pool: pool)
          arrays.each do |raw|
            if av = raw.validity
              vb.append_bitmap(av)
            else
              vb.append_valid_run(raw.length)
            end
          end
          out_valid = vb.finish
        end

        first.children.size.times do |ci|
          child_chunks = arrays.map { |a| a.as(StructArray).children[ci] }
          new_children << concat_arrays(child_chunks, pool)
        end
        StructArray.new(first.field_names.dup, new_children, total_len, out_valid, dt)
      rescue ex
        new_children.each(&.release)
        out_valid.try(&.release)
        vb.try(&.release)
        raise ex
      end
    end

    private def concat_dictionaries(
      arrays : Array(ColumnArray),
      pool : MemoryPool,
    ) : DictionaryArray
      first = arrays[0].as(DictionaryArray)
      dt = first.data_type
      arrays.each do |raw|
        unless raw.is_a?(DictionaryArray) && raw.data_type == dt
          raise TypeError.new("concat_arrays type mismatch: expected #{dt}, got #{raw.data_type}")
        end
      end

      total_len = sum_lengths_checked(arrays)
      val_chunks = arrays.map { |a| a.as(DictionaryArray).values }
      merged_vals = concat_arrays(val_chunks, pool)

      keys_buf : AlignedBuffer? = nil
      keys_arr : Int32Array? = nil
      vb : ValidityBitmapBuilder? = nil
      out_valid : ValidityBitmap? = nil

      begin
        keys_buf = AlignedBuffer.allocate(total_len.to_i64 * sizeof(Int32).to_i64, pool: pool, zero: true)
        has_nulls = arrays.any? { |a| !a.validity.nil? && a.null_count > 0 }
        vb = ValidityBitmapBuilder.new(total_len, pool: pool) if has_nulls

        out_kptr = keys_buf.as_ptr(Int32)
        row_off = 0
        dict_off = 0_i64
        arrays.each do |raw|
          arr = raw.as(DictionaryArray)
          len = arr.length
          src_kptr = arr.keys.values_ptr
          av = arr.validity
          dict_off_i32 = dict_off.to_i32

          if av
            len.times do |i|
              if av.valid?(i)
                out_kptr[row_off + i] = src_kptr[i] + dict_off_i32
              else
                out_kptr[row_off + i] = 0_i32
              end
            end
          else
            len.times do |i|
              out_kptr[row_off + i] = src_kptr[i] + dict_off_i32
            end
          end

          if v_builder = vb
            if av
              v_builder.append_bitmap(av)
            else
              v_builder.append_valid_run(len)
            end
          end

          row_off += len
          dict_off += arr.values.length.to_i64
          if dict_off > Int32::MAX
            raise OverflowError.new("DictionaryArray concatenated dictionary size #{dict_off} exceeds Int32::MAX")
          end
        end

        out_valid = vb.try(&.finish)
        kb = keys_buf
        keys_buf = nil
        keys_arr = Int32Array.new(kb, total_len, nil)
        DictionaryArray.new(keys_arr, merged_vals, out_valid, dt)
      rescue ex
        out_valid.try(&.release)
        vb.try(&.release)
        if ka = keys_arr
          ka.release
        else
          keys_buf.try(&.release)
        end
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
