require "arrow-array"
require "./take"
require "./dictionary_unifier"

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
      arrays.each(&.ensure_readable)

      if arrays.any?(&.is_a?(ConstantArray))
        sum_lengths_checked(arrays)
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
      when Float16Array    then concat_primitives(arrays, Float16, pool)
      when Int256Array     then concat_primitives(arrays, Int256, pool)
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
      when StructArray     then concat_structs(arrays, pool)
      when DictionaryArray then concat_dictionaries(arrays, pool)
      else
        sum_lengths_checked(arrays)
        RowRanges.collect(pool, arrays.size) do |ranges|
          arrays.each_with_index { |array, i| ranges.add(i, 0, array.length) }
          gather_ranges(arrays, ranges, pool)
        end
      end
    end

    # Concatenates a non-empty list of `RecordBatch`es into one dense `RecordBatch`.
    # Any filtered batch is compacted first so output has `selection == nil`.
    #
    # The result has *schema*, whose types the batches must have, also when there is
    # only one of them. Columns beyond those of *schema* are left out.
    def concat_batches(
      batches : Array(RecordBatch),
      schema : Schema,
      pool : MemoryPool = MemoryPool.default,
    ) : RecordBatch
      raise ArgumentError.new("Cannot concat empty batch list") if batches.empty?
      if batches.size == 1 && schema.equals_with_metadata?(batches[0].schema)
        return compact(batches[0], pool)
      end
      if narrow = batches.find { |batch| batch.schema.size < schema.size }
        raise SchemaError.new("Cannot concat a batch of #{narrow.schema.size} columns to a schema of #{schema.size} fields")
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
    ensure
      Arrow.keep_alive(arrays)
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
    ensure
      Arrow.keep_alive(arrays)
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
    ensure
      Arrow.keep_alive(arrays)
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
    ensure
      Arrow.keep_alive(arrays)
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
      # Step 1: Deduplicate all candidate data buffers in O(num_buffers) (no view scan!).
      dedup_map = Hash({UInt64, Int64, Int64}, Int32).new
      dedup_bufs = [] of AlignedBuffer
      chunk_remaps = Array(Array(Int32)).new(arrays.size)

      arrays.each do |raw|
        arr = raw.as(V)
        av = arr.validity
        has_nulls = true if !av.nil? && av.null_count > 0
        dbufs = arr.data_buffers
        remap = Array(Int32).new(dbufs.size) do |bi|
          b = dbufs[bi]
          key = {b.allocation.object_id, b.byte_offset, b.byte_length}
          if existing = dedup_map[key]?
            existing
          else
            new_idx = dedup_bufs.size
            dedup_map[key] = new_idx
            dedup_bufs << b
            new_idx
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

        # Fast path: zero data buffers across all chunks -> bulk memcpy views
        if dedup_bufs.empty?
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

        # Step 2: Single pass copying views into `out_views` with buffer_index remapped,
        # using register bitmask when nbufs <= 64 and branchless selection on mixed inline/outline views.
        nbufs = dedup_bufs.size
        use_mask = nbufs <= 64
        used_mask = 0_u64
        used = use_mask ? nil : Array(Bool).new(nbufs + 1, false)
        used_ptr = used ? used.to_unsafe : Pointer(Bool).null
        nbufs_u32 = nbufs.to_u32
        live_outline_bytes = 0_i64
        offset = 0

        arrays.each_with_index do |raw, ci|
          arr = raw.as(V)
          len = arr.length
          next if len == 0
          av = arr.validity
          src_ptr = arr.views_ptr
          src128 = arr.views.as_ptr(UInt128)
          dst_chunk = out_ptr + offset
          dst128 = (out_views.as_ptr(UInt128)) + offset
          remap = chunk_remaps[ci]
          chunk_nbufs_u32 = remap.size.to_u32

          if av && av.null_count > 0
            remap_ptr = remap.to_unsafe
            len.times do |i|
              if av.null?(i)
                dst_chunk[i] = StringView.new
              else
                v = src_ptr[i]
                if v.length > StringView::INLINE_MAX_LEN
                  bi = v.buffer_index
                  if bi.to_u32! >= chunk_nbufs_u32
                    raise IndexOutOfBoundsError.new("StringView buffer_index #{bi} out of bounds for #{remap.size} data buffers")
                  end
                  mapped = remap_ptr[bi]
                  dst_chunk[i] = StringView.new(v.length, v.prefix, mapped, v.buffer_offset)
                  if use_mask
                    used_mask |= (1_u64 << (mapped & 63))
                  else
                    used_ptr[mapped] = true
                  end
                  live_outline_bytes += v.length.to_i64
                else
                  dst128[i] = src128[i]
                end
              end
            end
          elsif remap.empty?
            # A view into a buffer would refer to one of another array from here on.
            if stray = (0...len).find { |i| src_ptr[i].length > StringView::INLINE_MAX_LEN }
              raise IndexOutOfBoundsError.new("StringView buffer_index #{src_ptr[stray].buffer_index} out of bounds for 0 data buffers")
            end
            AlignedLibC.memcpy(dst_chunk.as(Void*), src_ptr.as(Void*), (len.to_i64 * sizeof(StringView).to_i64).to_u64)
          else
            # Detect contiguous constant shift (remap[bi] == bi + shift) for branchless remap
            shift = remap[0]
            contiguous = true
            remap.each_with_index do |m, bi|
              if m != bi + shift
                contiguous = false
                break
              end
            end

            bad_bi = 0_u32
            if contiguous
              start = 0
              while start < len
                count = Math.min(256, len - start)
                live, lowest, highest = copy_shifted_views(src_ptr + start, dst_chunk + start, count, shift)
                live_outline_bytes += live
                if lowest <= highest && highest >= chunk_nbufs_u32
                  bad_bi = 1_u32
                  break
                end
                if lowest < highest
                  # Several buffers in one block: mark each of them.
                  count.times do |j|
                    v = dst_chunk[start + j]
                    next unless v.length > StringView::INLINE_MAX_LEN
                    use_mask ? (used_mask |= 1_u64 << v.buffer_index) : (used_ptr[v.buffer_index] = true)
                  end
                elsif lowest == highest
                  mapped = lowest.to_i32! + shift
                  use_mask ? (used_mask |= 1_u64 << mapped) : (used_ptr[mapped] = true)
                end
                start += count
              end
            else
              remap_ptr = remap.to_unsafe
              i = 0
              while i < len
                v = src_ptr[i]
                is_out = v.length > StringView::INLINE_MAX_LEN
                bi = is_out ? v.buffer_index.to_u32! : 0_u32
                in_range = bi < chunk_nbufs_u32
                bad_bi |= in_range ? 0_u32 : 1_u32
                safe_bi = (is_out && in_range) ? bi : 0_u32
                mapped = remap_ptr[safe_bi]
                dst_chunk[i] = StringView.new(v.length, v.prefix, is_out ? mapped : v.word_a, v.word_b)
                if use_mask
                  used_mask |= (is_out ? 1_u64 : 0_u64) << (mapped & 63)
                else
                  used_ptr[(is_out && in_range) ? mapped.to_u32! : nbufs_u32] = true
                end
                live_outline_bytes += is_out ? v.length.to_i64 : 0_i64
                i += 1
              end
            end

            if bad_bi != 0_u32
              len.times do |j|
                v = src_ptr[j]
                if v.length > StringView::INLINE_MAX_LEN && v.buffer_index.to_u32! >= chunk_nbufs_u32
                  raise IndexOutOfBoundsError.new("StringView buffer_index #{v.buffer_index} out of bounds for #{remap.size} data buffers")
                end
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

        # Step 3: Retain deduplicated live buffers zero-copy (or compact/prune if dead)
        all_data = if use_mask
                     finalize_view_data_buffers_with_mask(out_views, out_valid, total_len, dedup_bufs, used_mask, live_outline_bytes, pool)
                   else
                     finalize_view_data_buffers_with_used(out_views, out_valid, total_len, dedup_bufs, used.not_nil!, live_outline_bytes, pool)
                   end
        {out_views, all_data, total_len, out_valid}
      rescue ex
        out_valid.try(&.release)
        vb.try(&.release)
        out_views.release
        raise ex
      end
    ensure
      Arrow.keep_alive(arrays, out_views)
    end

    # Copies up to a few hundred views, adding *shift* to the buffer index of those
    # that are not inline. Returns the length of their texts and the range of their
    # old buffer indices. Free of branches, so that it is vectorized.
    private def copy_shifted_views(
      source : Pointer(StringView),
      target : Pointer(StringView),
      count : Int32,
      shift : Int32,
    ) : {Int64, UInt32, UInt32}
      src = source.as(Pointer(Int32))
      dst = target.as(Pointer(Int32))
      live = 0_i64
      lowest = UInt32::MAX
      highest = 0_u32
      i = 0
      while i < count
        length = src[4 &* i]
        prefix = src[4 &* i &+ 1]
        index = src[4 &* i &+ 2]
        offset = src[4 &* i &+ 3]
        outline = length > StringView::INLINE_MAX_LEN ? -1 : 0
        dst[4 &* i] = length
        dst[4 &* i &+ 1] = prefix
        dst[4 &* i &+ 2] = index &+ (shift & outline)
        dst[4 &* i &+ 3] = offset
        live &+= length & outline
        low = (index | ~outline).to_u32!
        high = (index & outline).to_u32!
        lowest = low if low < lowest
        highest = high if high > highest
        i &+= 1
      end
      {live, lowest, highest}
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

    # Returns `true` if `a` and `b` are views of the exact same dictionary memory
    # (cheap identity check, no value comparison).
    private def same_dictionary_values?(a : ColumnArray, b : ColumnArray) : Bool
      return true if a.same?(b)
      return false unless a.length == b.length && a.data_type == b.data_type
      return false unless same_validity?(a.validity, b.validity)

      case {a, b}
      when {Utf8ViewArray, Utf8ViewArray}, {BinaryViewArray, BinaryViewArray}
        same_view_storage?(a, b)
      when {PrimitiveArray, PrimitiveArray}             then same_region?(a.values, b.values)
      when {Decimal128Array, Decimal128Array}           then same_region?(a.values, b.values)
      when {IntervalArray, IntervalArray}               then same_region?(a.values, b.values)
      when {FixedSizeBinaryArray, FixedSizeBinaryArray} then same_region?(a.values, b.values)
      else                                                   false
      end
    end

    private def same_view_storage?(a : Utf8ViewArray | BinaryViewArray, b : Utf8ViewArray | BinaryViewArray) : Bool
      a_bufs = a.data_buffers
      b_bufs = b.data_buffers
      same_region?(a.views, b.views) && a_bufs.size == b_bufs.size &&
        a_bufs.each_with_index.all? { |buf, i| same_region?(buf, b_bufs[i]) }
    end

    private def same_validity?(a : ValidityBitmap?, b : ValidityBitmap?) : Bool
      return a.nil? && b.nil? if a.nil? || b.nil?
      a.bit_offset == b.bit_offset && same_region?(a.buffer, b.buffer)
    end

    private def same_region?(a : AlignedBuffer, b : AlignedBuffer) : Bool
      a.allocation.same?(b.allocation) && a.byte_offset == b.byte_offset && a.byte_length == b.byte_length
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
      dicts = arrays.map(&.as(DictionaryArray))
      merged_vals, translations = unify_dictionaries(dicts, pool)

      keys_buf : AlignedBuffer? = nil
      vb : ValidityBitmapBuilder? = nil
      out_valid : ValidityBitmap? = nil

      begin
        keys_buf = AlignedBuffer.allocate(total_len.to_i64 * sizeof(Int32).to_i64, pool: pool, zero: false)
        has_nulls = dicts.any? { |a| !a.validity.nil? && a.null_count > 0 }
        vb = ValidityBitmapBuilder.new(total_len, pool: pool) if has_nulls

        target = keys_buf.as_ptr(Int32)
        dicts.each_with_index do |arr, i|
          copy_dictionary_keys(arr, translations[i], target)
          target += arr.length
          if v_builder = vb
            if av = arr.validity
              v_builder.append_bitmap(av)
            else
              v_builder.append_valid_run(arr.length)
            end
          end
        end

        out_valid = vb.try(&.finish)
        DictionaryArray.new(Int32Array.new(keys_buf, total_len, nil), merged_vals, out_valid, dt)
      rescue ex
        out_valid.try(&.release)
        vb.try(&.release)
        keys_buf.try(&.release)
        merged_vals.release
        raise ex
      end
    end

    # One dictionary for all *dicts*, and the new index of each old key (`nil` where
    # the keys stay as they are).
    private def unify_dictionaries(
      dicts : Array(DictionaryArray),
      pool : MemoryPool,
    ) : {ColumnArray, Array(Slice(Int32)?)}
      first = dicts[0].values
      translations = Array(Slice(Int32)?).new(dicts.size)
      # Batches of one stream usually share a single dictionary: keep it as is.
      if dicts.all? { |d| same_dictionary_values?(first, d.values) }
        dicts.each { translations << nil }
        return {first.retain, translations}
      end

      unifier = DictionaryUnifier.new
      dicts.each do |d|
        # Hash the values in use rather than a dictionary much larger than the column.
        few_rows = d.length < d.values.length // 4
        translations << (few_rows ? unifier.add(d.values, d.keys, d.validity) : unifier.add(d.values))
      end
      {unifier.finish(pool), translations}
    end

    # Writes the keys of *array* to *target*, translated to a merged dictionary. Null
    # rows get key 0; any other key outside of the dictionary raises.
    private def copy_dictionary_keys(array : DictionaryArray, translation : Slice(Int32)?, target : Pointer(Int32)) : Nil
      len = array.length
      source = array.keys.values_ptr
      size = array.values.length.to_u32
      validity = array.validity
      validity = nil if validity && validity.null_count == 0

      if validity
        largest = 0_u32
        any_valid = false
        len.times do |i|
          valid = validity.valid?(i)
          key = valid ? source[i] : 0
          any_valid |= valid
          largest = Math.max(largest, key.to_u32!)
          target[i] = key
        end
        in_range = !any_valid || largest < size
      else
        largest = 0_u32
        i = 0
        while i < len
          key = source[i]
          largest = key.to_u32! if key.to_u32! > largest
          target[i] = key
          i &+= 1
        end
        in_range = len == 0 || largest < size
      end

      unless in_range
        len.times do |row|
          next if validity && validity.null?(row)
          next if source[row].to_u32! < size
          raise IndexOutOfBoundsError.new("Dictionary key #{source[row]} at row #{row} out of bounds for dictionary size #{size}")
        end
      end
      return unless translation

      map = translation.to_unsafe
      if validity
        len.times { |row| target[row] = map[target[row]] if validity.valid?(row) }
      else
        len.times { |row| target[row] = map[target[row]] }
      end
    ensure
      Arrow.keep_alive(array)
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
