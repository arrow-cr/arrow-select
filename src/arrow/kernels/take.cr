require "arrow-array"

module Arrow
  module Kernels
    extend self

    # Gathers elements at indices specified by `sel` into a new contiguous array.
    # For `Utf8ViewArray` and `BinaryViewArray`, gathers 16-byte views and either
    # retains live data buffers zero-copy or compacts dead data buffers (< 50% live).
    def take(
      array : ColumnArray,
      sel : SelectionVector,
      pool : MemoryPool = MemoryPool.default,
    ) : ColumnArray
      case array
      when Int8Array       then take_primitive(array, sel, pool)
      when Int16Array      then take_primitive(array, sel, pool)
      when Int32Array      then take_primitive(array, sel, pool)
      when Int64Array      then take_primitive(array, sel, pool)
      when UInt8Array      then take_primitive(array, sel, pool)
      when UInt16Array     then take_primitive(array, sel, pool)
      when UInt32Array     then take_primitive(array, sel, pool)
      when UInt64Array     then take_primitive(array, sel, pool)
      when Float32Array    then take_primitive(array, sel, pool)
      when Float64Array    then take_primitive(array, sel, pool)
      when BooleanArray    then take_boolean(array, sel, pool)
      when Utf8ViewArray   then take_utf8_view(array, sel, pool)
      when BinaryViewArray then take_binary_view(array, sel, pool)
      when Decimal128Array then take_decimal128(array, sel, pool)
      when IntervalArray   then take_interval(array, sel, pool)
      when NullColumnArray
        validate_selection!(sel, array.length)
        NullColumnArray.new(sel.length)
      when ListArray       then take_list(array, sel, pool)
      when StructArray     then take_struct(array, sel, pool)
      when MapArray        then take_map(array, sel, pool)
      when DictionaryArray then take_dictionary(array, sel, pool)
      when ConstantArray
        validate_selection!(sel, array.length)
        ConstantArray.new(array.value.retain, sel.length)
      else
        raise UnsupportedError.new("take not supported for #{array.class}")
      end
    end

    def take_primitive(
      array : PrimitiveArray(T),
      sel : SelectionVector,
      pool : MemoryPool = MemoryPool.default,
    ) : PrimitiveArray(T) forall T
      validate_selection!(sel, array.length)
      out_len = sel.length
      out_buf = AlignedBuffer.allocate(out_len.to_i64 * sizeof(T).to_i64, pool: pool, zero: false)
      out_ptr = out_buf.as_ptr(T)
      src_ptr = array.values_ptr
      sel_ptr = sel.indices_ptr
      out_valid : ValidityBitmap? = nil

      if src_valid = array.validity
        vb = ValidityBitmapBuilder.new(out_len, pool: pool)
        begin
          out_len.times do |i|
            idx = sel_ptr[i].to_i32
            if src_valid.valid?(idx)
              out_ptr[i] = src_ptr[idx]
              vb.append(true)
            else
              out_ptr[i] = T.zero
              vb.append(false)
            end
          end
          out_valid = vb.finish
          PrimitiveArray(T).new(out_buf, out_len, out_valid, array.data_type)
        rescue ex
          out_valid.try(&.release)
          vb.release
          out_buf.release
          raise ex
        end
      else
        begin
          i = 0
          limit = out_len - 7
          while i < limit
            i0 = sel_ptr[i]
            i1 = sel_ptr[i + 1]
            i2 = sel_ptr[i + 2]
            i3 = sel_ptr[i + 3]
            i4 = sel_ptr[i + 4]
            i5 = sel_ptr[i + 5]
            i6 = sel_ptr[i + 6]
            i7 = sel_ptr[i + 7]
            out_ptr[i] = src_ptr[i0]
            out_ptr[i + 1] = src_ptr[i1]
            out_ptr[i + 2] = src_ptr[i2]
            out_ptr[i + 3] = src_ptr[i3]
            out_ptr[i + 4] = src_ptr[i4]
            out_ptr[i + 5] = src_ptr[i5]
            out_ptr[i + 6] = src_ptr[i6]
            out_ptr[i + 7] = src_ptr[i7]
            i += 8
          end
          while i < out_len
            out_ptr[i] = src_ptr[sel_ptr[i]]
            i += 1
          end
          PrimitiveArray(T).new(out_buf, out_len, nil, array.data_type)
        rescue ex
          out_buf.release
          raise ex
        end
      end
    end

    def take_boolean(
      array : BooleanArray,
      sel : SelectionVector,
      pool : MemoryPool = MemoryPool.default,
    ) : BooleanArray
      validate_selection!(sel, array.length)
      out_len = sel.length
      words = ValidityBitmap.words_for_bits(out_len)
      val_buf = AlignedBuffer.allocate(words.to_i64 * 8_i64, pool: pool, zero: true)
      val_words = val_buf.as_ptr(UInt64)
      sel_ptr = sel.indices_ptr
      src_vals = array.values
      full_words = out_len >> 6
      rem = out_len & 63
      val_bm : ValidityBitmap? = nil

      if src_valid = array.validity
        valid_buf : AlignedBuffer? = nil
        out_valid : ValidityBitmap? = nil
        begin
          valid_buf = AlignedBuffer.allocate(words.to_i64 * 8_i64, pool: pool, zero: true)
          valid_words = valid_buf.as_ptr(UInt64)
          all_valid = true

          full_words.times do |w|
            base = w << 6
            vw = 0_u64
            nw = 0_u64
            64.times do |bit|
              idx = sel_ptr[base + bit].to_i32
              if src_valid.valid?(idx)
                nw |= (1_u64 << bit)
                vw |= (1_u64 << bit) if src_vals.valid?(idx)
              end
            end
            val_words[w] = vw
            valid_words[w] = nw
            all_valid = false if nw != UInt64::MAX
          end

          if rem > 0
            base = full_words << 6
            vw = 0_u64
            nw = 0_u64
            rem.times do |bit|
              idx = sel_ptr[base + bit].to_i32
              if src_valid.valid?(idx)
                nw |= (1_u64 << bit)
                vw |= (1_u64 << bit) if src_vals.valid?(idx)
              end
            end
            val_words[full_words] = vw
            valid_words[full_words] = nw
            mask = (1_u64 << rem) - 1_u64
            all_valid = false if nw != mask
          end

          if all_valid
            valid_buf.release
            valid_buf = nil
          else
            vb = valid_buf
            valid_buf = nil
            out_valid = ValidityBitmap.new(vb, 0, out_len)
          end

          val_bm = ValidityBitmap.new(val_buf, 0, out_len)
          BooleanArray.new(val_bm, out_valid, out_len)
        rescue ex
          out_valid.try(&.release)
          valid_buf.try(&.release)
          if bm = val_bm
            bm.release
          else
            val_buf.release
          end
          raise ex
        end
      else
        begin
          full_words.times do |w|
            base = w << 6
            vw = 0_u64
            64.times do |bit|
              vw |= (1_u64 << bit) if src_vals.valid?(sel_ptr[base + bit].to_i32)
            end
            val_words[w] = vw
          end

          if rem > 0
            base = full_words << 6
            vw = 0_u64
            rem.times do |bit|
              vw |= (1_u64 << bit) if src_vals.valid?(sel_ptr[base + bit].to_i32)
            end
            val_words[full_words] = vw
          end

          val_bm = ValidityBitmap.new(val_buf, 0, out_len)
          BooleanArray.new(val_bm, nil, out_len)
        rescue ex
          if bm = val_bm
            bm.release
          else
            val_buf.release
          end
          raise ex
        end
      end
    end

    def take_utf8_view(
      array : Utf8ViewArray,
      sel : SelectionVector,
      pool : MemoryPool = MemoryPool.default,
    ) : Utf8ViewArray
      validate_selection!(sel, array.length)
      out_views, out_valid = take_views_buffer(array, sel, pool)
      data_bufs : Array(AlignedBuffer)? = nil
      begin
        data_bufs = finalize_view_data_buffers(out_views, out_valid, sel.length, array.data_buffers, pool)
        Utf8ViewArray.new(out_views, data_bufs, sel.length, out_valid)
      rescue ex
        data_bufs.try(&.each(&.release))
        out_valid.try(&.release)
        out_views.release
        raise ex
      end
    end

    def take_binary_view(
      array : BinaryViewArray,
      sel : SelectionVector,
      pool : MemoryPool = MemoryPool.default,
    ) : BinaryViewArray
      validate_selection!(sel, array.length)
      out_views, out_valid = take_views_buffer(array, sel, pool)
      data_bufs : Array(AlignedBuffer)? = nil
      begin
        data_bufs = finalize_view_data_buffers(out_views, out_valid, sel.length, array.data_buffers, pool)
        BinaryViewArray.new(out_views, data_bufs, sel.length, out_valid)
      rescue ex
        data_bufs.try(&.each(&.release))
        out_valid.try(&.release)
        out_views.release
        raise ex
      end
    end

    def take_decimal128(
      array : Decimal128Array,
      sel : SelectionVector,
      pool : MemoryPool = MemoryPool.default,
    ) : Decimal128Array
      validate_selection!(sel, array.length)
      out_len = sel.length
      out_buf = AlignedBuffer.allocate(out_len.to_i64 * Decimal128Array::BYTE_WIDTH, pool: pool, zero: false)
      out_ptr = out_buf.as_ptr(Int128)
      src_ptr = array.values_ptr
      sel_ptr = sel.indices_ptr
      out_valid : ValidityBitmap? = nil

      if src_valid = array.validity
        vb = ValidityBitmapBuilder.new(out_len, pool: pool)
        begin
          out_len.times do |i|
            idx = sel_ptr[i].to_i32
            if src_valid.valid?(idx)
              out_ptr[i] = src_ptr[idx]
              vb.append(true)
            else
              out_ptr[i] = 0_i128
              vb.append(false)
            end
          end
          out_valid = vb.finish
          Decimal128Array.new(out_buf, out_len, out_valid, array.data_type)
        rescue ex
          out_valid.try(&.release)
          vb.release
          out_buf.release
          raise ex
        end
      else
        begin
          out_len.times { |i| out_ptr[i] = src_ptr[sel_ptr[i]] }
          Decimal128Array.new(out_buf, out_len, nil, array.data_type)
        rescue ex
          out_buf.release
          raise ex
        end
      end
    end

    def take_interval(
      array : IntervalArray,
      sel : SelectionVector,
      pool : MemoryPool = MemoryPool.default,
    ) : IntervalArray
      validate_selection!(sel, array.length)
      out_len = sel.length
      bw = array.byte_width.to_i64
      out_buf = AlignedBuffer.allocate(out_len.to_i64 * bw, pool: pool, zero: true)
      sel_ptr = sel.indices_ptr
      src_valid = array.validity
      vb : ValidityBitmapBuilder? = nil
      out_valid : ValidityBitmap? = nil

      begin
        if src_valid
          vb = ValidityBitmapBuilder.new(out_len, pool: pool)
          case array.unit
          when .year_month?
            op = out_buf.as_ptr(Int32)
            sp = array.year_month_ptr
            out_len.times do |i|
              idx = sel_ptr[i].to_i32
              if src_valid.valid?(idx)
                op[i] = sp[idx]
                vb.append(true)
              else
                vb.append(false)
              end
            end
          when .day_time?
            op = out_buf.as_ptr(Int64)
            sp = array.day_time_i64_ptr
            out_len.times do |i|
              idx = sel_ptr[i].to_i32
              if src_valid.valid?(idx)
                op[i] = sp[idx]
                vb.append(true)
              else
                vb.append(false)
              end
            end
          when .month_day_nano?
            op = out_buf.as_ptr(IntervalMonthDayNano)
            sp = array.month_day_nano_ptr
            out_len.times do |i|
              idx = sel_ptr[i].to_i32
              if src_valid.valid?(idx)
                op[i] = sp[idx]
                vb.append(true)
              else
                vb.append(false)
              end
            end
          end
          out_valid = vb.finish
        else
          case array.unit
          when .year_month?
            op = out_buf.as_ptr(Int32)
            sp = array.year_month_ptr
            out_len.times { |i| op[i] = sp[sel_ptr[i]] }
          when .day_time?
            op = out_buf.as_ptr(Int64)
            sp = array.day_time_i64_ptr
            out_len.times { |i| op[i] = sp[sel_ptr[i]] }
          when .month_day_nano?
            op = out_buf.as_ptr(IntervalMonthDayNano)
            sp = array.month_day_nano_ptr
            out_len.times { |i| op[i] = sp[sel_ptr[i]] }
          end
        end

        IntervalArray.new(out_buf, out_len, out_valid, array.data_type)
      rescue ex
        out_valid.try(&.release)
        vb.try(&.release)
        out_buf.release
        raise ex
      end
    end

    def take_dictionary(
      array : DictionaryArray,
      sel : SelectionVector,
      pool : MemoryPool = MemoryPool.default,
    ) : DictionaryArray
      validate_selection!(sel, array.length)
      out_len = sel.length
      sel_ptr = sel.indices_ptr
      new_keys = take_primitive(array.keys, sel, pool)
      vb : ValidityBitmapBuilder? = nil
      out_valid : ValidityBitmap? = nil
      ret_vals : ColumnArray? = nil
      begin
        if src_valid = array.validity
          vb = ValidityBitmapBuilder.new(out_len, pool: pool)
          out_len.times { |i| vb.append(src_valid.valid?(sel_ptr[i].to_i32)) }
          out_valid = vb.finish
        end
        ret_vals = array.values.retain
        DictionaryArray.new(new_keys, ret_vals, out_valid, array.data_type)
      rescue ex
        ret_vals.try(&.release)
        out_valid.try(&.release)
        vb.try(&.release)
        new_keys.release
        raise ex
      end
    end

    # Gathers elements using signed indices where `-1` (any negative index) produces SQL `NULL`
    # (used for Left / Right / Full outer joins). Raises `IndexOutOfBoundsError` if any index >= `array.length`.
    def take_nullable(
      array : ColumnArray,
      indices : Array(Int32),
      pool : MemoryPool = MemoryPool.default,
    ) : ColumnArray
      case array
      when Int8Array       then take_nullable_primitive(array, indices, pool)
      when Int16Array      then take_nullable_primitive(array, indices, pool)
      when Int32Array      then take_nullable_primitive(array, indices, pool)
      when Int64Array      then take_nullable_primitive(array, indices, pool)
      when UInt8Array      then take_nullable_primitive(array, indices, pool)
      when UInt16Array     then take_nullable_primitive(array, indices, pool)
      when UInt32Array     then take_nullable_primitive(array, indices, pool)
      when UInt64Array     then take_nullable_primitive(array, indices, pool)
      when Float32Array    then take_nullable_primitive(array, indices, pool)
      when Float64Array    then take_nullable_primitive(array, indices, pool)
      when BooleanArray    then take_nullable_boolean(array, indices, pool)
      when Utf8ViewArray   then take_nullable_utf8_view(array, indices, pool)
      when BinaryViewArray then take_nullable_binary_view(array, indices, pool)
      when Decimal128Array then take_nullable_decimal128(array, indices, pool)
      when IntervalArray   then take_nullable_interval(array, indices, pool)
      when NullColumnArray
        validate_nullable_indices!(indices, array.length)
        NullColumnArray.new(indices.size)
      when ConstantArray   then take_nullable_constant(array, indices, pool)
      when ListArray       then take_nullable_list(array, indices, pool)
      when StructArray     then take_nullable_struct(array, indices, pool)
      when MapArray        then take_nullable_map(array, indices, pool)
      when DictionaryArray then take_nullable_dictionary(array, indices, pool)
      else
        raise UnsupportedError.new("take_nullable not supported for #{array.class}")
      end
    end

    private def validate_selection!(sel : SelectionVector, array_len : Int32) : Nil
      out_len = sel.length
      return if out_len == 0
      if array_len <= 0
        raise IndexOutOfBoundsError.new(
          "SelectionVector index #{sel.indices_ptr[0]} out of bounds for array length #{array_len}"
        )
      end
      limit = array_len.to_u32
      sel_ptr = sel.indices_ptr
      i = 0
      while i < out_len
        idx = sel_ptr[i]
        if idx >= limit
          raise IndexOutOfBoundsError.new(
            "SelectionVector index #{idx} out of bounds for array length #{array_len}"
          )
        end
        i += 1
      end
    end

    private def validate_nullable_indices!(indices : Array(Int32), array_len : Int32) : Nil
      idx_ptr = indices.to_unsafe
      n = indices.size
      i = 0
      while i < n
        idx = idx_ptr[i]
        if idx >= array_len
          raise IndexOutOfBoundsError.new(
            "take_nullable index #{idx} out of bounds for array length #{array_len}"
          )
        end
        i += 1
      end
    end

    private def take_views_buffer(
      array : Utf8ViewArray | BinaryViewArray,
      sel : SelectionVector,
      pool : MemoryPool,
    ) : {AlignedBuffer, ValidityBitmap?}
      out_len = sel.length
      out_views = AlignedBuffer.allocate(out_len.to_i64 * sizeof(StringView).to_i64, pool: pool, zero: false)
      out_ptr = out_views.as_ptr(StringView)
      src_ptr = array.views_ptr
      sel_ptr = sel.indices_ptr

      out_valid = if src_valid = array.validity
                    vb = ValidityBitmapBuilder.new(out_len, pool: pool)
                    begin
                      out_len.times do |i|
                        idx = sel_ptr[i].to_i32
                        if src_valid.valid?(idx)
                          out_ptr[i] = src_ptr[idx]
                          vb.append(true)
                        else
                          out_ptr[i] = StringView.new
                          vb.append(false)
                        end
                      end
                      vb.finish
                    rescue ex
                      vb.release
                      out_views.release
                      raise ex
                    end
                  else
                    out128 = out_views.as_ptr(UInt128)
                    src128 = array.views.as_ptr(UInt128)
                    i = 0
                    limit = out_len - 7
                    while i < limit
                      i0 = sel_ptr[i]
                      i1 = sel_ptr[i + 1]
                      i2 = sel_ptr[i + 2]
                      i3 = sel_ptr[i + 3]
                      i4 = sel_ptr[i + 4]
                      i5 = sel_ptr[i + 5]
                      i6 = sel_ptr[i + 6]
                      i7 = sel_ptr[i + 7]
                      out128[i] = src128[i0]
                      out128[i + 1] = src128[i1]
                      out128[i + 2] = src128[i2]
                      out128[i + 3] = src128[i3]
                      out128[i + 4] = src128[i4]
                      out128[i + 5] = src128[i5]
                      out128[i + 6] = src128[i6]
                      out128[i + 7] = src128[i7]
                      i += 8
                    end
                    while i < out_len
                      out128[i] = src128[sel_ptr[i]]
                      i += 1
                    end
                    nil
                  end
      {out_views, out_valid}
    end

    # Analyzes surviving out-of-line views in `out_views` and:
    # - Returns empty `data_buffers` when `out_len == 0` or zero outline views survived
    # - Compacts live outline strings into a single buffer when live bytes < 50% of referenced buffer bytes
    # - Otherwise retains only referenced buffers zero-copy (remapping indices if some blocks became dead)
    private def finalize_view_data_buffers(
      out_views : AlignedBuffer,
      out_valid : ValidityBitmap?,
      out_len : Int32,
      src_bufs : Array(AlignedBuffer),
      pool : MemoryPool,
    ) : Array(AlignedBuffer)
      return [] of AlignedBuffer if out_len == 0 || src_bufs.empty?

      nbufs = src_bufs.size
      used = Array(Bool).new(nbufs, false)
      out_ptr = out_views.as_ptr(StringView)
      live_outline_bytes = 0_i64

      if out_valid
        out_len.times do |i|
          next if out_valid.null?(i)
          v = out_ptr[i]
          if v.length > StringView::INLINE_MAX_LEN
            bi = v.buffer_index
            if bi < 0 || bi >= nbufs
              raise IndexOutOfBoundsError.new("StringView buffer_index #{bi} out of bounds for #{nbufs} data buffers")
            end
            used[bi] = true
            live_outline_bytes += v.length.to_i64
          end
        end
      else
        out_len.times do |i|
          v = out_ptr[i]
          if v.length > StringView::INLINE_MAX_LEN
            bi = v.buffer_index
            if bi < 0 || bi >= nbufs
              raise IndexOutOfBoundsError.new("StringView buffer_index #{bi} out of bounds for #{nbufs} data buffers")
            end
            used[bi] = true
            live_outline_bytes += v.length.to_i64
          end
        end
      end

      return [] of AlignedBuffer if live_outline_bytes == 0_i64

      used_count = 0
      used_buf_bytes = 0_i64
      nbufs.times do |bi|
        if used[bi]
          used_count += 1
          used_buf_bytes += src_bufs[bi].byte_length
        end
      end

      if live_outline_bytes <= Int32::MAX && live_outline_bytes * 2_i64 < used_buf_bytes
        packed = AlignedBuffer.allocate(live_outline_bytes, pool: pool, zero: false)
        begin
          packed_ptr = packed.data_ptr
          pos = 0_i64
          src_bufs_ptr = src_bufs.to_unsafe
          if out_valid
            out_len.times do |i|
              next if out_valid.null?(i)
              v = out_ptr[i]
              if v.length > StringView::INLINE_MAX_LEN
                b = src_bufs_ptr[v.buffer_index]
                AlignedLibC.memcpy((packed_ptr + pos).as(Void*), (b.data_ptr + v.buffer_offset).as(Void*), v.length.to_u64)
                out_ptr[i] = StringView.new(v.length, v.prefix, 0, pos.to_i32)
                pos += v.length.to_i64
              end
            end
          else
            out_len.times do |i|
              v = out_ptr[i]
              if v.length > StringView::INLINE_MAX_LEN
                b = src_bufs_ptr[v.buffer_index]
                AlignedLibC.memcpy((packed_ptr + pos).as(Void*), (b.data_ptr + v.buffer_offset).as(Void*), v.length.to_u64)
                out_ptr[i] = StringView.new(v.length, v.prefix, 0, pos.to_i32)
                pos += v.length.to_i64
              end
            end
          end
          return [packed]
        rescue ex
          packed.release
          raise ex
        end
      end

      if used_count == nbufs
        retained = Array(AlignedBuffer).new(nbufs)
        begin
          src_bufs.each { |b| retained << b.retain }
          retained
        rescue ex
          retained.each(&.release)
          raise ex
        end
      else
        remap = Array(Int32).new(nbufs, -1)
        retained = Array(AlignedBuffer).new(used_count)
        begin
          nbufs.times do |bi|
            if used[bi]
              remap[bi] = retained.size
              retained << src_bufs[bi].retain
            end
          end
          remap_ptr = remap.to_unsafe
          if out_valid
            out_len.times do |i|
              next if out_valid.null?(i)
              v = out_ptr[i]
              if v.length > StringView::INLINE_MAX_LEN
                out_ptr[i] = StringView.new(v.length, v.prefix, remap_ptr[v.buffer_index], v.buffer_offset)
              end
            end
          else
            out_len.times do |i|
              v = out_ptr[i]
              if v.length > StringView::INLINE_MAX_LEN
                out_ptr[i] = StringView.new(v.length, v.prefix, remap_ptr[v.buffer_index], v.buffer_offset)
              end
            end
          end
          retained
        rescue ex
          retained.each(&.release)
          raise ex
        end
      end
    end

    private def take_nullable_primitive(
      array : PrimitiveArray(T),
      indices : Array(Int32),
      pool : MemoryPool,
    ) : PrimitiveArray(T) forall T
      arr_len = array.length
      out_len = indices.size
      idx_ptr = indices.to_unsafe
      out_buf = AlignedBuffer.allocate(out_len.to_i64 * sizeof(T).to_i64, pool: pool, zero: true)
      out_ptr = out_buf.as_ptr(T)
      src_ptr = array.values_ptr
      src_valid = array.validity
      vb : ValidityBitmapBuilder? = nil
      out_valid : ValidityBitmap? = nil
      begin
        vb = ValidityBitmapBuilder.new(out_len, pool: pool)
        out_len.times do |i|
          idx = idx_ptr[i]
          if idx < 0
            vb.append(false)
          elsif idx >= arr_len
            raise IndexOutOfBoundsError.new("take_nullable index #{idx} out of bounds for array length #{arr_len}")
          elsif src_valid && src_valid.null?(idx)
            vb.append(false)
          else
            out_ptr[i] = src_ptr[idx]
            vb.append(true)
          end
        end

        out_valid = vb.finish
        PrimitiveArray(T).new(out_buf, out_len, out_valid, array.data_type)
      rescue ex
        out_valid.try(&.release)
        vb.try(&.release)
        out_buf.release
        raise ex
      end
    end

    private def take_nullable_boolean(
      array : BooleanArray,
      indices : Array(Int32),
      pool : MemoryPool,
    ) : BooleanArray
      arr_len = array.length
      out_len = indices.size
      idx_ptr = indices.to_unsafe
      words = ValidityBitmap.words_for_bits(out_len)
      val_buf = AlignedBuffer.allocate(words.to_i64 * 8_i64, pool: pool, zero: true)
      val_ptr = val_buf.data_ptr
      src_vals = array.values
      src_valid = array.validity
      vb : ValidityBitmapBuilder? = nil
      out_valid : ValidityBitmap? = nil
      val_bm : ValidityBitmap? = nil
      begin
        vb = ValidityBitmapBuilder.new(out_len, pool: pool)
        out_len.times do |i|
          idx = idx_ptr[i]
          if idx < 0
            vb.append(false)
          elsif idx >= arr_len
            raise IndexOutOfBoundsError.new("take_nullable index #{idx} out of bounds for array length #{arr_len}")
          elsif src_valid && src_valid.null?(idx)
            vb.append(false)
          else
            val_ptr[i >> 3] |= (1_u8 << (i & 7)) if src_vals.valid?(idx)
            vb.append(true)
          end
        end

        out_valid = vb.finish
        val_bm = ValidityBitmap.new(val_buf, 0, out_len)
        BooleanArray.new(val_bm, out_valid, out_len)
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

    private def take_nullable_utf8_view(
      array : Utf8ViewArray,
      indices : Array(Int32),
      pool : MemoryPool,
    ) : Utf8ViewArray
      out_views, out_valid = take_nullable_views_buffer(array, indices, pool)
      data_bufs : Array(AlignedBuffer)? = nil
      begin
        data_bufs = finalize_view_data_buffers(out_views, out_valid, indices.size, array.data_buffers, pool)
        Utf8ViewArray.new(out_views, data_bufs, indices.size, out_valid)
      rescue ex
        data_bufs.try(&.each(&.release))
        out_valid.try(&.release)
        out_views.release
        raise ex
      end
    end

    private def take_nullable_binary_view(
      array : BinaryViewArray,
      indices : Array(Int32),
      pool : MemoryPool,
    ) : BinaryViewArray
      out_views, out_valid = take_nullable_views_buffer(array, indices, pool)
      data_bufs : Array(AlignedBuffer)? = nil
      begin
        data_bufs = finalize_view_data_buffers(out_views, out_valid, indices.size, array.data_buffers, pool)
        BinaryViewArray.new(out_views, data_bufs, indices.size, out_valid)
      rescue ex
        data_bufs.try(&.each(&.release))
        out_valid.try(&.release)
        out_views.release
        raise ex
      end
    end

    private def take_nullable_views_buffer(
      array : Utf8ViewArray | BinaryViewArray,
      indices : Array(Int32),
      pool : MemoryPool,
    ) : {AlignedBuffer, ValidityBitmap?}
      arr_len = array.length
      out_len = indices.size
      idx_ptr = indices.to_unsafe
      out_views = AlignedBuffer.allocate(out_len.to_i64 * sizeof(StringView).to_i64, pool: pool, zero: true)
      out_ptr = out_views.as_ptr(StringView)
      src_ptr = array.views_ptr
      src_valid = array.validity
      vb : ValidityBitmapBuilder? = nil
      begin
        vb = ValidityBitmapBuilder.new(out_len, pool: pool)
        out_len.times do |i|
          idx = idx_ptr[i]
          if idx < 0
            vb.append(false)
          elsif idx >= arr_len
            raise IndexOutOfBoundsError.new("take_nullable index #{idx} out of bounds for array length #{arr_len}")
          elsif src_valid && src_valid.null?(idx)
            vb.append(false)
          else
            out_ptr[i] = src_ptr[idx]
            vb.append(true)
          end
        end
        {out_views, vb.finish}
      rescue ex
        vb.try(&.release)
        out_views.release
        raise ex
      end
    end

    private def take_nullable_decimal128(
      array : Decimal128Array,
      indices : Array(Int32),
      pool : MemoryPool,
    ) : Decimal128Array
      arr_len = array.length
      out_len = indices.size
      idx_ptr = indices.to_unsafe
      out_buf = AlignedBuffer.allocate(out_len.to_i64 * Decimal128Array::BYTE_WIDTH, pool: pool, zero: true)
      out_ptr = out_buf.as_ptr(Int128)
      src_ptr = array.values_ptr
      src_valid = array.validity
      vb : ValidityBitmapBuilder? = nil
      out_valid : ValidityBitmap? = nil
      begin
        vb = ValidityBitmapBuilder.new(out_len, pool: pool)
        out_len.times do |i|
          idx = idx_ptr[i]
          if idx < 0
            vb.append(false)
          elsif idx >= arr_len
            raise IndexOutOfBoundsError.new("take_nullable index #{idx} out of bounds for array length #{arr_len}")
          elsif src_valid && src_valid.null?(idx)
            vb.append(false)
          else
            out_ptr[i] = src_ptr[idx]
            vb.append(true)
          end
        end
        out_valid = vb.finish
        Decimal128Array.new(out_buf, out_len, out_valid, array.data_type)
      rescue ex
        out_valid.try(&.release)
        vb.try(&.release)
        out_buf.release
        raise ex
      end
    end

    private def take_nullable_interval(
      array : IntervalArray,
      indices : Array(Int32),
      pool : MemoryPool,
    ) : IntervalArray
      arr_len = array.length
      out_len = indices.size
      idx_ptr = indices.to_unsafe
      bw = array.byte_width.to_i64
      out_buf = AlignedBuffer.allocate(out_len.to_i64 * bw, pool: pool, zero: true)
      src_valid = array.validity
      vb : ValidityBitmapBuilder? = nil
      out_valid : ValidityBitmap? = nil
      begin
        vb = ValidityBitmapBuilder.new(out_len, pool: pool)
        case array.unit
        when .year_month?
          op = out_buf.as_ptr(Int32)
          sp = array.year_month_ptr
          out_len.times do |i|
            idx = idx_ptr[i]
            if idx < 0
              vb.append(false)
            elsif idx >= arr_len
              raise IndexOutOfBoundsError.new("take_nullable index #{idx} out of bounds for array length #{arr_len}")
            elsif src_valid && src_valid.null?(idx)
              vb.append(false)
            else
              op[i] = sp[idx]
              vb.append(true)
            end
          end
        when .day_time?
          op = out_buf.as_ptr(Int64)
          sp = array.day_time_i64_ptr
          out_len.times do |i|
            idx = idx_ptr[i]
            if idx < 0
              vb.append(false)
            elsif idx >= arr_len
              raise IndexOutOfBoundsError.new("take_nullable index #{idx} out of bounds for array length #{arr_len}")
            elsif src_valid && src_valid.null?(idx)
              vb.append(false)
            else
              op[i] = sp[idx]
              vb.append(true)
            end
          end
        when .month_day_nano?
          op = out_buf.as_ptr(IntervalMonthDayNano)
          sp = array.month_day_nano_ptr
          out_len.times do |i|
            idx = idx_ptr[i]
            if idx < 0
              vb.append(false)
            elsif idx >= arr_len
              raise IndexOutOfBoundsError.new("take_nullable index #{idx} out of bounds for array length #{arr_len}")
            elsif src_valid && src_valid.null?(idx)
              vb.append(false)
            else
              op[i] = sp[idx]
              vb.append(true)
            end
          end
        end
        out_valid = vb.finish
        IntervalArray.new(out_buf, out_len, out_valid, array.data_type)
      rescue ex
        out_valid.try(&.release)
        vb.try(&.release)
        out_buf.release
        raise ex
      end
    end

    private def take_nullable_constant(
      array : ConstantArray,
      indices : Array(Int32),
      pool : MemoryPool,
    ) : ColumnArray
      validate_nullable_indices!(indices, array.length)
      if array.null?(0) || !indices.any? { |idx| idx < 0 }
        return ConstantArray.new(array.value.retain, indices.size)
      end
      mapped = Array(Int32).new(indices.size) { |i| indices[i] < 0 ? -1 : 0 }
      take_nullable(array.value, mapped, pool)
    end

    private def take_nullable_dictionary(
      array : DictionaryArray,
      indices : Array(Int32),
      pool : MemoryPool,
    ) : DictionaryArray
      arr_len = array.length
      out_len = indices.size
      idx_ptr = indices.to_unsafe
      src_valid = array.validity
      vb : ValidityBitmapBuilder? = nil
      out_valid : ValidityBitmap? = nil
      new_keys : Int32Array? = nil
      ret_vals : ColumnArray? = nil
      begin
        vb = ValidityBitmapBuilder.new(out_len, pool: pool)
        out_len.times do |i|
          idx = idx_ptr[i]
          if idx < 0
            vb.append(false)
          elsif idx >= arr_len
            raise IndexOutOfBoundsError.new("take_nullable index #{idx} out of bounds for array length #{arr_len}")
          else
            vb.append(src_valid.nil? || src_valid.valid?(idx))
          end
        end
        out_valid = vb.finish
        new_keys = take_nullable_primitive(array.keys, indices, pool)
        ret_vals = array.values.retain
        DictionaryArray.new(new_keys, ret_vals, out_valid, array.data_type)
      rescue ex
        ret_vals.try(&.release)
        new_keys.try(&.release)
        out_valid.try(&.release)
        vb.try(&.release)
        raise ex
      end
    end

    def take_list(
      array : ListArray,
      sel : SelectionVector,
      pool : MemoryPool = MemoryPool.default,
    ) : ListArray
      validate_selection!(sel, array.length)
      out_len = sel.length
      sel_ptr = sel.indices_ptr
      child_indices = [] of UInt32
      builder = ListArrayBuilder.new(out_len, pool: pool)
      begin
        out_len.times do |i|
          idx = sel_ptr[i].to_i32
          if array.null?(idx)
            builder.append_null
          else
            s, e = array.value_range(idx)
            builder.append_list(e - s)
            (s...e).each { |ci| child_indices << ci.to_u32 }
          end
        end
        child_sel = SelectionVector.from_indices(child_indices, pool: pool)
        begin
          new_vals = take(array.values, child_sel, pool)
          begin
            builder.finish(new_vals, array.data_type)
          rescue ex
            new_vals.release
            raise ex
          end
        ensure
          child_sel.release
        end
      rescue ex
        builder.release
        raise ex
      end
    end

    def take_map(
      array : MapArray,
      sel : SelectionVector,
      pool : MemoryPool = MemoryPool.default,
    ) : MapArray
      validate_selection!(sel, array.length)
      out_len = sel.length
      sel_ptr = sel.indices_ptr
      child_indices = [] of UInt32
      builder = MapArrayBuilder.new(out_len, pool: pool)
      begin
        out_len.times do |i|
          idx = sel_ptr[i].to_i32
          if array.null?(idx)
            builder.append_null
          else
            s, e = array.entry_range(idx)
            builder.append_map(e - s)
            (s...e).each { |ci| child_indices << ci.to_u32 }
          end
        end
        child_sel = SelectionVector.from_indices(child_indices, pool: pool)
        begin
          new_entries = take_struct(array.entries, child_sel, pool)
          begin
            builder.finish(new_entries, array.data_type)
          rescue ex
            new_entries.release
            raise ex
          end
        ensure
          child_sel.release
        end
      rescue ex
        builder.release
        raise ex
      end
    end

    def take_struct(
      array : StructArray,
      sel : SelectionVector,
      pool : MemoryPool = MemoryPool.default,
    ) : StructArray
      validate_selection!(sel, array.length)
      out_len = sel.length
      sel_ptr = sel.indices_ptr
      vb : ValidityBitmapBuilder? = nil
      out_valid : ValidityBitmap? = nil
      new_children = Array(ColumnArray).new(array.children.size)
      begin
        if src_valid = array.validity
          vb = ValidityBitmapBuilder.new(out_len, pool: pool)
          out_len.times { |i| vb.append(src_valid.valid?(sel_ptr[i].to_i32)) }
          out_valid = vb.finish
        end
        array.children.each { |c| new_children << take(c, sel, pool) }
        StructArray.new(array.field_names.dup, new_children, out_len, out_valid, array.data_type)
      rescue ex
        new_children.each(&.release)
        out_valid.try(&.release)
        vb.try(&.release)
        raise ex
      end
    end

    private def take_nullable_list(
      array : ListArray,
      indices : Array(Int32),
      pool : MemoryPool,
    ) : ListArray
      arr_len = array.length
      out_len = indices.size
      idx_ptr = indices.to_unsafe
      child_indices = [] of UInt32
      builder = ListArrayBuilder.new(out_len, pool: pool)
      begin
        out_len.times do |i|
          idx = idx_ptr[i]
          if idx < 0
            builder.append_null
          elsif idx >= arr_len
            raise IndexOutOfBoundsError.new("take_nullable index #{idx} out of bounds for array length #{arr_len}")
          elsif array.null?(idx)
            builder.append_null
          else
            s, e = array.value_range(idx)
            builder.append_list(e - s)
            (s...e).each { |ci| child_indices << ci.to_u32 }
          end
        end
        child_sel = SelectionVector.from_indices(child_indices, pool: pool)
        begin
          new_vals = take(array.values, child_sel, pool)
          begin
            builder.finish(new_vals, array.data_type)
          rescue ex
            new_vals.release
            raise ex
          end
        ensure
          child_sel.release
        end
      rescue ex
        builder.release
        raise ex
      end
    end

    private def take_nullable_map(
      array : MapArray,
      indices : Array(Int32),
      pool : MemoryPool,
    ) : MapArray
      arr_len = array.length
      out_len = indices.size
      idx_ptr = indices.to_unsafe
      child_indices = [] of UInt32
      builder = MapArrayBuilder.new(out_len, pool: pool)
      begin
        out_len.times do |i|
          idx = idx_ptr[i]
          if idx < 0
            builder.append_null
          elsif idx >= arr_len
            raise IndexOutOfBoundsError.new("take_nullable index #{idx} out of bounds for array length #{arr_len}")
          elsif array.null?(idx)
            builder.append_null
          else
            s, e = array.entry_range(idx)
            builder.append_map(e - s)
            (s...e).each { |ci| child_indices << ci.to_u32 }
          end
        end
        child_sel = SelectionVector.from_indices(child_indices, pool: pool)
        begin
          new_entries = take_struct(array.entries, child_sel, pool)
          begin
            builder.finish(new_entries, array.data_type)
          rescue ex
            new_entries.release
            raise ex
          end
        ensure
          child_sel.release
        end
      rescue ex
        builder.release
        raise ex
      end
    end

    private def take_nullable_struct(
      array : StructArray,
      indices : Array(Int32),
      pool : MemoryPool,
    ) : StructArray
      arr_len = array.length
      out_len = indices.size
      idx_ptr = indices.to_unsafe
      src_valid = array.validity
      vb : ValidityBitmapBuilder? = nil
      out_valid : ValidityBitmap? = nil
      new_children = Array(ColumnArray).new(array.children.size)
      begin
        vb = ValidityBitmapBuilder.new(out_len, pool: pool)
        out_len.times do |i|
          idx = idx_ptr[i]
          if idx < 0
            vb.append(false)
          elsif idx >= arr_len
            raise IndexOutOfBoundsError.new("take_nullable index #{idx} out of bounds for array length #{arr_len}")
          else
            vb.append(src_valid.nil? || src_valid.valid?(idx))
          end
        end
        out_valid = vb.finish
        array.children.each { |c| new_children << take_nullable(c, indices, pool) }
        StructArray.new(array.field_names.dup, new_children, out_len, out_valid, array.data_type)
      rescue ex
        new_children.each(&.release)
        out_valid.try(&.release)
        vb.try(&.release)
        raise ex
      end
    end

    # ------------------------------------------------------------------
    # Zip / If-Then-Else Kernel
    # ------------------------------------------------------------------

    # Selects element `i` from `truthy` where `mask[i] == true` (non-null),
    # and from `falsy` where `mask[i]` is `false` or `NULL`.
    def zip(
      mask : BooleanArray,
      truthy : ColumnArray,
      falsy : ColumnArray,
      pool : MemoryPool = MemoryPool.default,
    ) : ColumnArray
      len = mask.length
      unless truthy.length == len && falsy.length == len
        raise ArgumentError.new(
          "zip length mismatch: mask=#{len}, truthy=#{truthy.length}, falsy=#{falsy.length}"
        )
      end

      t : ColumnArray = truthy
      f : ColumnArray = falsy

      if t.is_a?(ConstantArray) || f.is_a?(ConstantArray)
        t_dense = t.is_a?(ConstantArray) ? materialize_constant(t, pool) : t.retain
        f_dense = begin
          f.is_a?(ConstantArray) ? materialize_constant(f, pool) : f.retain
        rescue ex
          t_dense.release
          raise ex
        end
        begin
          return zip(mask, t_dense, f_dense, pool)
        ensure
          t_dense.release
          f_dense.release
        end
      end

      if t.is_a?(NullColumnArray) && f.is_a?(NullColumnArray)
        return NullColumnArray.new(len)
      elsif t.is_a?(NullColumnArray)
        indices = Array(Int32).new(len) { |i| (mask.valid?(i) && mask.raw_value(i)) ? -1 : i }
        return take_nullable(f, indices, pool)
      elsif f.is_a?(NullColumnArray)
        indices = Array(Int32).new(len) { |i| (mask.valid?(i) && mask.raw_value(i)) ? i : -1 }
        return take_nullable(t, indices, pool)
      end

      unless t.data_type == f.data_type
        raise TypeError.new("zip type mismatch: #{t.data_type} vs #{f.data_type}")
      end

      case {t, f}
      when {Int8Array, Int8Array}             then zip_primitive(mask, t, f, pool)
      when {Int16Array, Int16Array}           then zip_primitive(mask, t, f, pool)
      when {Int32Array, Int32Array}           then zip_primitive(mask, t, f, pool)
      when {Int64Array, Int64Array}           then zip_primitive(mask, t, f, pool)
      when {UInt8Array, UInt8Array}           then zip_primitive(mask, t, f, pool)
      when {UInt16Array, UInt16Array}         then zip_primitive(mask, t, f, pool)
      when {UInt32Array, UInt32Array}         then zip_primitive(mask, t, f, pool)
      when {UInt64Array, UInt64Array}         then zip_primitive(mask, t, f, pool)
      when {Float32Array, Float32Array}       then zip_primitive(mask, t, f, pool)
      when {Float64Array, Float64Array}       then zip_primitive(mask, t, f, pool)
      when {BooleanArray, BooleanArray}       then zip_boolean(mask, t, f, pool)
      when {Utf8ViewArray, Utf8ViewArray}     then zip_utf8_view(mask, t, f, pool)
      when {BinaryViewArray, BinaryViewArray} then zip_binary_view(mask, t, f, pool)
      when {Decimal128Array, Decimal128Array} then zip_decimal128(mask, t, f, pool)
      when {IntervalArray, IntervalArray}     then zip_interval(mask, t, f, pool)
      when {ListArray, ListArray}             then zip_list(mask, t, f, pool)
      when {StructArray, StructArray}         then zip_struct(mask, t, f, pool)
      when {MapArray, MapArray}               then zip_map(mask, t, f, pool)
      when {DictionaryArray, DictionaryArray} then zip_dictionary(mask, t, f, pool)
      else
        raise UnsupportedError.new("zip not supported for #{t.class} and #{f.class}")
      end
    end

    # Alias for `zip`.
    def if_then_else(
      mask : BooleanArray,
      truthy : ColumnArray,
      falsy : ColumnArray,
      pool : MemoryPool = MemoryPool.default,
    ) : ColumnArray
      zip(mask, truthy, falsy, pool)
    end

    def materialize_constant(
      array : ConstantArray,
      pool : MemoryPool = MemoryPool.default,
    ) : ColumnArray
      sel = SelectionVector.from_indices(Array(UInt32).new(array.length, 0_u32), pool: pool)
      begin
        take(array.value, sel, pool)
      ensure
        sel.release
      end
    end

    @[AlwaysInline]
    private def mask_select_word(
      mv_ptr : Pointer(UInt8),
      mv_len : Int64,
      mv_off : Int64,
      mn_ptr : Pointer(UInt8)?,
      mn_len : Int64,
      mn_off : Int64,
      bit_off : Int64,
    ) : UInt64
      mv = ValidityBitmap.read_word_at(mv_ptr, mv_len, mv_off + bit_off)
      if mnp = mn_ptr
        mv & ValidityBitmap.read_word_at(mnp, mn_len, mn_off + bit_off)
      else
        mv
      end
    end

    private def zip_primitive(
      mask : BooleanArray,
      truthy : PrimitiveArray(T),
      falsy : PrimitiveArray(T),
      pool : MemoryPool,
    ) : PrimitiveArray(T) forall T
      len = mask.length
      out_buf = AlignedBuffer.allocate(len.to_i64 * sizeof(T).to_i64, pool: pool, zero: false)
      out_ptr = out_buf.as_ptr(T)
      t_ptr = truthy.values_ptr
      f_ptr = falsy.values_ptr
      t_valid = truthy.validity
      f_valid = falsy.validity

      mv_bm = mask.values
      mv_ptr = mv_bm.buffer.data_ptr
      mv_len = mv_bm.buffer.byte_length
      mv_off = mv_bm.bit_offset.to_i64
      mn_bm = mask.validity
      mn_ptr = mn_bm.try(&.buffer.data_ptr)
      mn_len = mn_bm ? mn_bm.buffer.byte_length : 0_i64
      mn_off = mn_bm ? mn_bm.bit_offset.to_i64 : 0_i64

      full_words = len >> 6
      rem = len & 63
      elem_bytes = sizeof(T).to_i64

      # Zero-null output fast path: neither truthy nor falsy has nulls
      if (t_valid.nil? || truthy.null_count == 0) && (f_valid.nil? || falsy.null_count == 0)
        begin
          full_words.times do |w|
            base = w << 6
            sel_w = mask_select_word(mv_ptr, mv_len, mv_off, mn_ptr, mn_len, mn_off, base.to_i64)
            if sel_w == UInt64::MAX
              AlignedLibC.memcpy((out_ptr + base).as(Void*), (t_ptr + base).as(Void*), (64_i64 * elem_bytes).to_u64)
            elsif sel_w == 0_u64
              AlignedLibC.memcpy((out_ptr + base).as(Void*), (f_ptr + base).as(Void*), (64_i64 * elem_bytes).to_u64)
            else
              64.times do |bit|
                out_ptr[base + bit] = ((sel_w >> bit) & 1_u64) != 0_u64 ? t_ptr[base + bit] : f_ptr[base + bit]
              end
            end
          end
          if rem > 0
            base = full_words << 6
            sel_w = mask_select_word(mv_ptr, mv_len, mv_off, mn_ptr, mn_len, mn_off, base.to_i64)
            rem.times do |bit|
              out_ptr[base + bit] = ((sel_w >> bit) & 1_u64) != 0_u64 ? t_ptr[base + bit] : f_ptr[base + bit]
            end
          end
          return PrimitiveArray(T).new(out_buf, len, nil, truthy.data_type)
        rescue ex
          out_buf.release
          raise ex
        end
      end

      # Nullable path: word-wise output validity computation
      words = ValidityBitmap.words_for_bits(len)
      valid_buf : AlignedBuffer? = nil
      out_valid : ValidityBitmap? = nil
      begin
        valid_buf = AlignedBuffer.allocate(words.to_i64 * 8_i64, pool: pool, zero: true)
        valid_words = valid_buf.as_ptr(UInt64)
        tn_ptr = t_valid.try(&.buffer.data_ptr)
        tn_len = t_valid ? t_valid.buffer.byte_length : 0_i64
        tn_off = t_valid ? t_valid.bit_offset.to_i64 : 0_i64
        fn_ptr = f_valid.try(&.buffer.data_ptr)
        fn_len = f_valid ? f_valid.buffer.byte_length : 0_i64
        fn_off = f_valid ? f_valid.bit_offset.to_i64 : 0_i64

        all_valid = true
        full_words.times do |w|
          base = w << 6
          bit_off = base.to_i64
          sel_w = mask_select_word(mv_ptr, mv_len, mv_off, mn_ptr, mn_len, mn_off, bit_off)
          tn_w = tn_ptr ? ValidityBitmap.read_word_at(tn_ptr, tn_len, tn_off + bit_off) : UInt64::MAX
          fn_w = fn_ptr ? ValidityBitmap.read_word_at(fn_ptr, fn_len, fn_off + bit_off) : UInt64::MAX
          ov = (sel_w & tn_w) | (~sel_w & fn_w)
          valid_words[w] = ov
          all_valid = false if ov != UInt64::MAX

          64.times do |bit|
            if ((ov >> bit) & 1_u64) != 0_u64
              out_ptr[base + bit] = ((sel_w >> bit) & 1_u64) != 0_u64 ? t_ptr[base + bit] : f_ptr[base + bit]
            else
              out_ptr[base + bit] = T.zero
            end
          end
        end

        if rem > 0
          base = full_words << 6
          bit_off = base.to_i64
          sel_w = mask_select_word(mv_ptr, mv_len, mv_off, mn_ptr, mn_len, mn_off, bit_off)
          tn_w = tn_ptr ? ValidityBitmap.read_word_at(tn_ptr, tn_len, tn_off + bit_off) : UInt64::MAX
          fn_w = fn_ptr ? ValidityBitmap.read_word_at(fn_ptr, fn_len, fn_off + bit_off) : UInt64::MAX
          tail_mask = (1_u64 << rem) - 1_u64
          ov = ((sel_w & tn_w) | (~sel_w & fn_w)) & tail_mask
          valid_words[full_words] = ov
          all_valid = false if ov != tail_mask

          rem.times do |bit|
            if ((ov >> bit) & 1_u64) != 0_u64
              out_ptr[base + bit] = ((sel_w >> bit) & 1_u64) != 0_u64 ? t_ptr[base + bit] : f_ptr[base + bit]
            else
              out_ptr[base + bit] = T.zero
            end
          end
        end

        if all_valid
          valid_buf.release
          valid_buf = nil
        else
          vb = valid_buf
          valid_buf = nil
          out_valid = ValidityBitmap.new(vb, 0, len)
        end
        PrimitiveArray(T).new(out_buf, len, out_valid, truthy.data_type)
      rescue ex
        out_valid.try(&.release)
        valid_buf.try(&.release)
        out_buf.release
        raise ex
      end
    end

    private def zip_boolean(
      mask : BooleanArray,
      truthy : BooleanArray,
      falsy : BooleanArray,
      pool : MemoryPool,
    ) : BooleanArray
      len = mask.length
      words = ValidityBitmap.words_for_bits(len)
      val_buf = AlignedBuffer.allocate(words.to_i64 * 8_i64, pool: pool, zero: true)
      val_words = val_buf.as_ptr(UInt64)
      full_words = len >> 6
      rem = len & 63

      mv_bm = mask.values
      mv_ptr = mv_bm.buffer.data_ptr
      mv_len = mv_bm.buffer.byte_length
      mv_off = mv_bm.bit_offset.to_i64
      mn_bm = mask.validity
      mn_ptr = mn_bm.try(&.buffer.data_ptr)
      mn_len = mn_bm ? mn_bm.buffer.byte_length : 0_i64
      mn_off = mn_bm ? mn_bm.bit_offset.to_i64 : 0_i64

      tv_bm = truthy.values
      tv_ptr = tv_bm.buffer.data_ptr
      tv_len = tv_bm.buffer.byte_length
      tv_off = tv_bm.bit_offset.to_i64
      fv_bm = falsy.values
      fv_ptr = fv_bm.buffer.data_ptr
      fv_len = fv_bm.buffer.byte_length
      fv_off = fv_bm.bit_offset.to_i64

      t_valid = truthy.validity
      f_valid = falsy.validity
      has_null_inputs = !t_valid.nil? || !f_valid.nil?

      valid_buf : AlignedBuffer? = nil
      out_valid : ValidityBitmap? = nil
      val_bm : ValidityBitmap? = nil
      begin
        if has_null_inputs
          valid_buf = AlignedBuffer.allocate(words.to_i64 * 8_i64, pool: pool, zero: true)
          valid_words = valid_buf.as_ptr(UInt64)
          tn_ptr = t_valid.try(&.buffer.data_ptr)
          tn_len = t_valid ? t_valid.buffer.byte_length : 0_i64
          tn_off = t_valid ? t_valid.bit_offset.to_i64 : 0_i64
          fn_ptr = f_valid.try(&.buffer.data_ptr)
          fn_len = f_valid ? f_valid.buffer.byte_length : 0_i64
          fn_off = f_valid ? f_valid.bit_offset.to_i64 : 0_i64
          all_valid = true

          full_words.times do |w|
            bit_off = w.to_i64 << 6
            sel_w = mask_select_word(mv_ptr, mv_len, mv_off, mn_ptr, mn_len, mn_off, bit_off)
            tv_w = ValidityBitmap.read_word_at(tv_ptr, tv_len, tv_off + bit_off)
            fv_w = ValidityBitmap.read_word_at(fv_ptr, fv_len, fv_off + bit_off)
            tn_w = tn_ptr ? ValidityBitmap.read_word_at(tn_ptr, tn_len, tn_off + bit_off) : UInt64::MAX
            fn_w = fn_ptr ? ValidityBitmap.read_word_at(fn_ptr, fn_len, fn_off + bit_off) : UInt64::MAX
            ov = (sel_w & tn_w) | (~sel_w & fn_w)
            val_words[w] = ((sel_w & tv_w) | (~sel_w & fv_w)) & ov
            valid_words[w] = ov
            all_valid = false if ov != UInt64::MAX
          end

          if rem > 0
            bit_off = full_words.to_i64 << 6
            sel_w = mask_select_word(mv_ptr, mv_len, mv_off, mn_ptr, mn_len, mn_off, bit_off)
            tv_w = ValidityBitmap.read_word_at(tv_ptr, tv_len, tv_off + bit_off)
            fv_w = ValidityBitmap.read_word_at(fv_ptr, fv_len, fv_off + bit_off)
            tn_w = tn_ptr ? ValidityBitmap.read_word_at(tn_ptr, tn_len, tn_off + bit_off) : UInt64::MAX
            fn_w = fn_ptr ? ValidityBitmap.read_word_at(fn_ptr, fn_len, fn_off + bit_off) : UInt64::MAX
            tail_mask = (1_u64 << rem) - 1_u64
            ov = ((sel_w & tn_w) | (~sel_w & fn_w)) & tail_mask
            val_words[full_words] = ((sel_w & tv_w) | (~sel_w & fv_w)) & ov
            valid_words[full_words] = ov
            all_valid = false if ov != tail_mask
          end

          if all_valid
            valid_buf.release
            valid_buf = nil
          else
            vb = valid_buf
            valid_buf = nil
            out_valid = ValidityBitmap.new(vb, 0, len)
          end
        else
          full_words.times do |w|
            bit_off = w.to_i64 << 6
            sel_w = mask_select_word(mv_ptr, mv_len, mv_off, mn_ptr, mn_len, mn_off, bit_off)
            tv_w = ValidityBitmap.read_word_at(tv_ptr, tv_len, tv_off + bit_off)
            fv_w = ValidityBitmap.read_word_at(fv_ptr, fv_len, fv_off + bit_off)
            val_words[w] = (sel_w & tv_w) | (~sel_w & fv_w)
          end
          if rem > 0
            bit_off = full_words.to_i64 << 6
            sel_w = mask_select_word(mv_ptr, mv_len, mv_off, mn_ptr, mn_len, mn_off, bit_off)
            tv_w = ValidityBitmap.read_word_at(tv_ptr, tv_len, tv_off + bit_off)
            fv_w = ValidityBitmap.read_word_at(fv_ptr, fv_len, fv_off + bit_off)
            tail_mask = (1_u64 << rem) - 1_u64
            val_words[full_words] = ((sel_w & tv_w) | (~sel_w & fv_w)) & tail_mask
          end
        end

        val_bm = ValidityBitmap.new(val_buf, 0, len)
        BooleanArray.new(val_bm, out_valid, len)
      rescue ex
        out_valid.try(&.release)
        valid_buf.try(&.release)
        if bm = val_bm
          bm.release
        else
          val_buf.release
        end
        raise ex
      end
    end

    private def zip_utf8_view(
      mask : BooleanArray,
      truthy : Utf8ViewArray,
      falsy : Utf8ViewArray,
      pool : MemoryPool,
    ) : Utf8ViewArray
      out_views, data_bufs, out_valid = zip_views(mask, truthy, falsy, pool)
      begin
        Utf8ViewArray.new(out_views, data_bufs, mask.length, out_valid)
      rescue ex
        out_valid.try(&.release)
        data_bufs.each(&.release)
        out_views.release
        raise ex
      end
    end

    private def zip_binary_view(
      mask : BooleanArray,
      truthy : BinaryViewArray,
      falsy : BinaryViewArray,
      pool : MemoryPool,
    ) : BinaryViewArray
      out_views, data_bufs, out_valid = zip_views(mask, truthy, falsy, pool)
      begin
        BinaryViewArray.new(out_views, data_bufs, mask.length, out_valid)
      rescue ex
        out_valid.try(&.release)
        data_bufs.each(&.release)
        out_views.release
        raise ex
      end
    end

    private def zip_views(
      mask : BooleanArray,
      truthy : Utf8ViewArray | BinaryViewArray,
      falsy : Utf8ViewArray | BinaryViewArray,
      pool : MemoryPool,
    ) : {AlignedBuffer, Array(AlignedBuffer), ValidityBitmap?}
      len = mask.length
      out_views = AlignedBuffer.allocate(len.to_i64 * sizeof(StringView).to_i64, pool: pool, zero: true)
      out_ptr = out_views.as_ptr(StringView)
      t_ptr = truthy.views_ptr
      f_ptr = falsy.views_ptr
      f_buf_shift = truthy.data_buffers.size
      vb : ValidityBitmapBuilder? = nil
      out_valid : ValidityBitmap? = nil
      data_bufs : Array(AlignedBuffer)? = nil

      begin
        vb = ValidityBitmapBuilder.new(len, pool: pool)
        len.times do |i|
          if mask.valid?(i) && mask.raw_value(i)
            if truthy.valid?(i)
              out_ptr[i] = t_ptr[i]
              vb.append(true)
            else
              vb.append(false)
            end
          else
            if falsy.valid?(i)
              v = f_ptr[i]
              if v.length > StringView::INLINE_MAX_LEN && f_buf_shift > 0
                out_ptr[i] = StringView.new(v.length, v.prefix, v.buffer_index + f_buf_shift, v.buffer_offset)
              else
                out_ptr[i] = v
              end
              vb.append(true)
            else
              vb.append(false)
            end
          end
        end
        out_valid = vb.finish

        combined_src = Array(AlignedBuffer).new(truthy.data_buffers.size + falsy.data_buffers.size)
        truthy.data_buffers.each { |b| combined_src << b }
        falsy.data_buffers.each { |b| combined_src << b }
        data_bufs = finalize_view_data_buffers(out_views, out_valid, len, combined_src, pool)
        {out_views, data_bufs, out_valid}
      rescue ex
        data_bufs.try(&.each(&.release))
        out_valid.try(&.release)
        vb.try(&.release)
        out_views.release
        raise ex
      end
    end

    private def zip_decimal128(
      mask : BooleanArray,
      truthy : Decimal128Array,
      falsy : Decimal128Array,
      pool : MemoryPool,
    ) : Decimal128Array
      len = mask.length
      out_buf = AlignedBuffer.allocate(len.to_i64 * Decimal128Array::BYTE_WIDTH, pool: pool, zero: true)
      out_ptr = out_buf.as_ptr(Int128)
      t_ptr = truthy.values_ptr
      f_ptr = falsy.values_ptr
      vb : ValidityBitmapBuilder? = nil
      out_valid : ValidityBitmap? = nil
      begin
        vb = ValidityBitmapBuilder.new(len, pool: pool)
        len.times do |i|
          if mask.valid?(i) && mask.raw_value(i)
            if truthy.valid?(i)
              out_ptr[i] = t_ptr[i]
              vb.append(true)
            else
              vb.append(false)
            end
          else
            if falsy.valid?(i)
              out_ptr[i] = f_ptr[i]
              vb.append(true)
            else
              vb.append(false)
            end
          end
        end
        out_valid = vb.finish
        Decimal128Array.new(out_buf, len, out_valid, truthy.data_type)
      rescue ex
        out_valid.try(&.release)
        vb.try(&.release)
        out_buf.release
        raise ex
      end
    end

    private def zip_interval(
      mask : BooleanArray,
      truthy : IntervalArray,
      falsy : IntervalArray,
      pool : MemoryPool,
    ) : IntervalArray
      len = mask.length
      bw = truthy.byte_width.to_i64
      out_buf = AlignedBuffer.allocate(len.to_i64 * bw, pool: pool, zero: true)
      vb : ValidityBitmapBuilder? = nil
      out_valid : ValidityBitmap? = nil
      begin
        vb = ValidityBitmapBuilder.new(len, pool: pool)
        case truthy.unit
        when .year_month?
          op = out_buf.as_ptr(Int32)
          tp = truthy.year_month_ptr
          fp = falsy.year_month_ptr
          len.times do |i|
            if mask.valid?(i) && mask.raw_value(i)
              if truthy.valid?(i)
                op[i] = tp[i]
                vb.append(true)
              else
                vb.append(false)
              end
            else
              if falsy.valid?(i)
                op[i] = fp[i]
                vb.append(true)
              else
                vb.append(false)
              end
            end
          end
        when .day_time?
          op = out_buf.as_ptr(Int64)
          tp = truthy.day_time_i64_ptr
          fp = falsy.day_time_i64_ptr
          len.times do |i|
            if mask.valid?(i) && mask.raw_value(i)
              if truthy.valid?(i)
                op[i] = tp[i]
                vb.append(true)
              else
                vb.append(false)
              end
            else
              if falsy.valid?(i)
                op[i] = fp[i]
                vb.append(true)
              else
                vb.append(false)
              end
            end
          end
        when .month_day_nano?
          op = out_buf.as_ptr(IntervalMonthDayNano)
          tp = truthy.month_day_nano_ptr
          fp = falsy.month_day_nano_ptr
          len.times do |i|
            if mask.valid?(i) && mask.raw_value(i)
              if truthy.valid?(i)
                op[i] = tp[i]
                vb.append(true)
              else
                vb.append(false)
              end
            else
              if falsy.valid?(i)
                op[i] = fp[i]
                vb.append(true)
              else
                vb.append(false)
              end
            end
          end
        end
        out_valid = vb.finish
        IntervalArray.new(out_buf, len, out_valid, truthy.data_type)
      rescue ex
        out_valid.try(&.release)
        vb.try(&.release)
        out_buf.release
        raise ex
      end
    end

    private def zip_list(
      mask : BooleanArray,
      truthy : ListArray,
      falsy : ListArray,
      pool : MemoryPool,
    ) : ListArray
      len = mask.length
      combined_vals = concat_arrays([truthy.values, falsy.values] of ColumnArray, pool)
      builder : ListArrayBuilder? = nil
      begin
        f_shift = truthy.values.length
        child_indices = [] of UInt32
        builder = ListArrayBuilder.new(len, pool: pool)
        len.times do |i|
          if mask.valid?(i) && mask.raw_value(i)
            if truthy.null?(i)
              builder.append_null
            else
              s, e = truthy.value_range(i)
              builder.append_list(e - s)
              (s...e).each { |ci| child_indices << ci.to_u32 }
            end
          else
            if falsy.null?(i)
              builder.append_null
            else
              s, e = falsy.value_range(i)
              builder.append_list(e - s)
              (s...e).each { |ci| child_indices << (ci + f_shift).to_u32 }
            end
          end
        end
        child_sel = SelectionVector.from_indices(child_indices, pool: pool)
        begin
          new_vals = take(combined_vals, child_sel, pool)
          begin
            builder.finish(new_vals, truthy.data_type)
          rescue ex
            new_vals.release
            raise ex
          end
        ensure
          child_sel.release
        end
      rescue ex
        builder.try(&.release)
        raise ex
      ensure
        combined_vals.release
      end
    end

    private def zip_map(
      mask : BooleanArray,
      truthy : MapArray,
      falsy : MapArray,
      pool : MemoryPool,
    ) : MapArray
      len = mask.length
      combined_entries = concat_arrays([truthy.entries, falsy.entries] of ColumnArray, pool).as(StructArray)
      builder : MapArrayBuilder? = nil
      begin
        f_shift = truthy.entries.length
        child_indices = [] of UInt32
        builder = MapArrayBuilder.new(len, pool: pool)
        len.times do |i|
          if mask.valid?(i) && mask.raw_value(i)
            if truthy.null?(i)
              builder.append_null
            else
              s, e = truthy.entry_range(i)
              builder.append_map(e - s)
              (s...e).each { |ci| child_indices << ci.to_u32 }
            end
          else
            if falsy.null?(i)
              builder.append_null
            else
              s, e = falsy.entry_range(i)
              builder.append_map(e - s)
              (s...e).each { |ci| child_indices << (ci + f_shift).to_u32 }
            end
          end
        end
        child_sel = SelectionVector.from_indices(child_indices, pool: pool)
        begin
          new_entries = take_struct(combined_entries, child_sel, pool)
          begin
            builder.finish(new_entries, truthy.data_type)
          rescue ex
            new_entries.release
            raise ex
          end
        ensure
          child_sel.release
        end
      rescue ex
        builder.try(&.release)
        raise ex
      ensure
        combined_entries.release
      end
    end

    private def zip_struct(
      mask : BooleanArray,
      truthy : StructArray,
      falsy : StructArray,
      pool : MemoryPool,
    ) : StructArray
      len = mask.length
      vb : ValidityBitmapBuilder? = nil
      out_valid : ValidityBitmap? = nil
      new_children = Array(ColumnArray).new(truthy.children.size)
      begin
        vb = ValidityBitmapBuilder.new(len, pool: pool)
        len.times do |i|
          if mask.valid?(i) && mask.raw_value(i)
            vb.append(truthy.valid?(i))
          else
            vb.append(falsy.valid?(i))
          end
        end
        out_valid = vb.finish
        truthy.children.size.times do |ci|
          new_children << zip(mask, truthy.children[ci], falsy.children[ci], pool)
        end
        StructArray.new(truthy.field_names.dup, new_children, len, out_valid, truthy.data_type)
      rescue ex
        new_children.each(&.release)
        out_valid.try(&.release)
        vb.try(&.release)
        raise ex
      end
    end

    private def zip_dictionary(
      mask : BooleanArray,
      truthy : DictionaryArray,
      falsy : DictionaryArray,
      pool : MemoryPool,
    ) : DictionaryArray
      len = mask.length
      combined_vals = concat_arrays([truthy.values, falsy.values] of ColumnArray, pool)
      keys_buf : AlignedBuffer? = nil
      keys_arr : Int32Array? = nil
      vb : ValidityBitmapBuilder? = nil
      out_valid : ValidityBitmap? = nil
      begin
        f_shift = truthy.values.length
        keys_buf = AlignedBuffer.allocate(len.to_i64 * sizeof(Int32).to_i64, pool: pool, zero: true)
        vb = ValidityBitmapBuilder.new(len, pool: pool)
        kptr = keys_buf.as_ptr(Int32)
        tk = truthy.keys.values_ptr
        fk = falsy.keys.values_ptr
        len.times do |i|
          if mask.valid?(i) && mask.raw_value(i)
            if truthy.valid?(i)
              kptr[i] = tk[i]
              vb.append(true)
            else
              vb.append(false)
            end
          else
            if falsy.valid?(i)
              kptr[i] = fk[i] + f_shift
              vb.append(true)
            else
              vb.append(false)
            end
          end
        end
        out_valid = vb.finish
        kb = keys_buf
        keys_buf = nil
        keys_arr = Int32Array.new(kb, len, nil)
        DictionaryArray.new(keys_arr, combined_vals, out_valid, truthy.data_type)
      rescue ex
        out_valid.try(&.release)
        vb.try(&.release)
        if ka = keys_arr
          ka.release
        else
          keys_buf.try(&.release)
        end
        combined_vals.release
        raise ex
      end
    end

    # Compacts a `RecordBatch` by materializing its `SelectionVector` into
    # dense contiguous columns (preserving any changelog `ops`). If the batch
    # has no `SelectionVector`, returns a zero-copy retained handle.
    def compact(
      batch : RecordBatch,
      pool : MemoryPool = MemoryPool.default,
    ) : RecordBatch
      sel = batch.selection
      return batch.retain unless sel

      new_cols = Array(ColumnArray).new(batch.columns.size)
      new_ops : Int8Array? = nil
      begin
        batch.columns.each { |col| new_cols << take(col, sel, pool) }
        new_ops = batch.ops.try { |o| take_primitive(o, sel, pool) }
        RecordBatch.new(batch.schema, new_cols, sel.length, nil, new_ops)
      rescue ex
        new_ops.try(&.release)
        new_cols.each(&.release)
        raise ex
      end
    end

    # Filters a single array by a boolean mask.
    def filter(
      array : ColumnArray,
      mask : BooleanArray,
      pool : MemoryPool = MemoryPool.default,
    ) : ColumnArray
      raise ArgumentError.new("Filter mask length #{mask.length} != array length #{array.length}") unless array.length == mask.length

      sel = SelectionVector.from_boolean_array(mask, pool)
      begin
        take(array, sel, pool)
      ensure
        sel.release
      end
    end

    # Filters a `RecordBatch` using late materialization (`SelectionVector`).
    def filter_batch(
      batch : RecordBatch,
      mask : BooleanArray,
      pool : MemoryPool = MemoryPool.default,
      compact_threshold : Float64 = 0.25,
    ) : RecordBatch
      raise ArgumentError.new("Filter mask length #{mask.length} != batch row_count #{batch.row_count}") unless batch.row_count == mask.length
      return batch.retain if batch.row_count == 0

      sel = SelectionVector.from_boolean_array(mask, pool)
      begin
        return batch.retain if sel.length == batch.row_count

        filtered = batch.with_selection(sel, pool)
        if filtered.selection.try(&.selectivity(filtered.physical_row_count)).try { |s| s < compact_threshold }
          begin
            compact(filtered, pool)
          ensure
            filtered.release
          end
        else
          filtered
        end
      ensure
        sel.release
      end
    end
  end
end
