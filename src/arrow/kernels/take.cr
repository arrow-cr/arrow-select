require "arrow-array"

module Arrow
  module Kernels
    extend self

    # Gathers elements at indices specified by `sel` into a new contiguous array.
    # For `Utf8ViewArray` and `BinaryViewArray`, only 16-byte views are gathered
    # while out-of-line data buffers are retained zero-copy.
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
      when NullColumnArray then NullColumnArray.new(sel.length)
      when ListArray       then take_list(array, sel, pool)
      when StructArray     then take_struct(array, sel, pool)
      when MapArray        then take_map(array, sel, pool)
      when DictionaryArray then take_dictionary(array, sel, pool)
      when ConstantArray   then ConstantArray.new(array.value.retain, sel.length)
      else
        raise UnsupportedError.new("take not supported for #{array.class}")
      end
    end

    def take_primitive(
      array : PrimitiveArray(T),
      sel : SelectionVector,
      pool : MemoryPool = MemoryPool.default,
    ) : PrimitiveArray(T) forall T
      out_len = sel.length
      out_buf = AlignedBuffer.allocate(out_len.to_i64 * sizeof(T), pool: pool, zero: false)
      out_ptr = out_buf.as_ptr(T)
      src_ptr = array.values_ptr
      sel_ptr = sel.indices_ptr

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
          PrimitiveArray(T).new(out_buf, out_len, vb.finish, array.data_type)
        rescue ex
          vb.release
          out_buf.release
          raise ex
        end
      else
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
      end
    end

    def take_boolean(
      array : BooleanArray,
      sel : SelectionVector,
      pool : MemoryPool = MemoryPool.default,
    ) : BooleanArray
      out_len = sel.length
      words = ValidityBitmap.words_for_bits(out_len)
      val_buf = AlignedBuffer.allocate(words.to_i64 * 8, pool: pool, zero: true)
      val_ptr = val_buf.data_ptr
      sel_ptr = sel.indices_ptr
      src_vals = array.values

      if src_valid = array.validity
        vb = ValidityBitmapBuilder.new(out_len, pool: pool)
        begin
          out_len.times do |i|
            idx = sel_ptr[i].to_i32
            if src_valid.valid?(idx)
              val_ptr[i >> 3] |= (1_u8 << (i & 7)) if src_vals.valid?(idx)
              vb.append(true)
            else
              vb.append(false)
            end
          end
          BooleanArray.new(ValidityBitmap.new(val_buf, 0, out_len), vb.finish, out_len)
        rescue ex
          vb.release
          val_buf.release
          raise ex
        end
      else
        out_len.times do |i|
          idx = sel_ptr[i].to_i32
          val_ptr[i >> 3] |= (1_u8 << (i & 7)) if src_vals.valid?(idx)
        end
        BooleanArray.new(ValidityBitmap.new(val_buf, 0, out_len), nil, out_len)
      end
    end

    def take_utf8_view(
      array : Utf8ViewArray,
      sel : SelectionVector,
      pool : MemoryPool = MemoryPool.default,
    ) : Utf8ViewArray
      out_views, out_valid = take_views_buffer(array, sel, pool)
      retained_data = array.data_buffers.map(&.retain)
      Utf8ViewArray.new(out_views, retained_data, sel.length, out_valid)
    end

    def take_binary_view(
      array : BinaryViewArray,
      sel : SelectionVector,
      pool : MemoryPool = MemoryPool.default,
    ) : BinaryViewArray
      out_views, out_valid = take_views_buffer(array, sel, pool)
      retained_data = array.data_buffers.map(&.retain)
      BinaryViewArray.new(out_views, retained_data, sel.length, out_valid)
    end

    def take_decimal128(
      array : Decimal128Array,
      sel : SelectionVector,
      pool : MemoryPool = MemoryPool.default,
    ) : Decimal128Array
      out_len = sel.length
      out_buf = AlignedBuffer.allocate(out_len.to_i64 * Decimal128Array::BYTE_WIDTH, pool: pool, zero: false)
      out_ptr = out_buf.as_ptr(Int128)
      src_ptr = array.values_ptr
      sel_ptr = sel.indices_ptr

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
          Decimal128Array.new(out_buf, out_len, vb.finish, array.data_type)
        rescue ex
          vb.release
          out_buf.release
          raise ex
        end
      else
        out_len.times { |i| out_ptr[i] = src_ptr[sel_ptr[i]] }
        Decimal128Array.new(out_buf, out_len, nil, array.data_type)
      end
    end

    def take_interval(
      array : IntervalArray,
      sel : SelectionVector,
      pool : MemoryPool = MemoryPool.default,
    ) : IntervalArray
      out_len = sel.length
      bw = array.byte_width
      out_buf = AlignedBuffer.allocate(out_len.to_i64 * bw, pool: pool, zero: true)
      sel_ptr = sel.indices_ptr
      src_valid = array.validity

      out_valid = if src_valid
                    vb = ValidityBitmapBuilder.new(out_len, pool: pool)
                    begin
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
                      vb.finish
                    rescue ex
                      vb.release
                      out_buf.release
                      raise ex
                    end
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
                    nil
                  end

      IntervalArray.new(out_buf, out_len, out_valid, array.data_type)
    end

    def take_dictionary(
      array : DictionaryArray,
      sel : SelectionVector,
      pool : MemoryPool = MemoryPool.default,
    ) : DictionaryArray
      out_len = sel.length
      sel_ptr = sel.indices_ptr
      new_keys = take_primitive(array.keys, sel, pool)
      out_valid = if src_valid = array.validity
                    vb = ValidityBitmapBuilder.new(out_len, pool: pool)
                    begin
                      out_len.times { |i| vb.append(src_valid.valid?(sel_ptr[i].to_i32)) }
                      vb.finish
                    rescue ex
                      vb.release
                      new_keys.release
                      raise ex
                    end
                  else
                    nil
                  end
      DictionaryArray.new(new_keys, array.values.retain, out_valid, array.data_type)
    end

    # Gathers elements using signed indices where `-1` produces SQL `NULL`
    # (used for Left / Right / Full outer joins).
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
      when NullColumnArray then NullColumnArray.new(indices.size)
      when ConstantArray   then take_nullable_constant(array, indices, pool)
      when ListArray       then take_nullable_list(array, indices, pool)
      when StructArray     then take_nullable_struct(array, indices, pool)
      when MapArray        then take_nullable_map(array, indices, pool)
      when DictionaryArray then take_nullable_dictionary(array, indices, pool)
      else
        raise UnsupportedError.new("take_nullable not supported for #{array.class}")
      end
    end

    private def take_views_buffer(
      array : Utf8ViewArray | BinaryViewArray,
      sel : SelectionVector,
      pool : MemoryPool,
    ) : {AlignedBuffer, ValidityBitmap?}
      out_len = sel.length
      out_views = AlignedBuffer.allocate(out_len.to_i64 * sizeof(StringView), pool: pool, zero: false)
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

    private def take_nullable_primitive(
      array : PrimitiveArray(T),
      indices : Array(Int32),
      pool : MemoryPool,
    ) : PrimitiveArray(T) forall T
      out_len = indices.size
      idx_ptr = indices.to_unsafe
      out_buf = AlignedBuffer.allocate(out_len.to_i64 * sizeof(T), pool: pool, zero: true)
      out_ptr = out_buf.as_ptr(T)
      src_ptr = array.values_ptr
      src_valid = array.validity
      vb = ValidityBitmapBuilder.new(out_len, pool: pool)
      begin
        out_len.times do |i|
          idx = idx_ptr[i]
          if idx < 0 || (src_valid && src_valid.null?(idx))
            vb.append(false)
          else
            out_ptr[i] = src_ptr[idx]
            vb.append(true)
          end
        end

        PrimitiveArray(T).new(out_buf, out_len, vb.finish, array.data_type)
      rescue ex
        vb.release
        out_buf.release
        raise ex
      end
    end

    private def take_nullable_boolean(
      array : BooleanArray,
      indices : Array(Int32),
      pool : MemoryPool,
    ) : BooleanArray
      out_len = indices.size
      words = ValidityBitmap.words_for_bits(out_len)
      val_buf = AlignedBuffer.allocate(words.to_i64 * 8, pool: pool, zero: true)
      val_ptr = val_buf.data_ptr
      src_vals = array.values
      src_valid = array.validity
      vb = ValidityBitmapBuilder.new(out_len, pool: pool)
      begin
        out_len.times do |i|
          idx = indices[i]
          if idx < 0 || (src_valid && src_valid.null?(idx))
            vb.append(false)
          else
            val_ptr[i >> 3] |= (1_u8 << (i & 7)) if src_vals.valid?(idx)
            vb.append(true)
          end
        end

        BooleanArray.new(ValidityBitmap.new(val_buf, 0, out_len), vb.finish, out_len)
      rescue ex
        vb.release
        val_buf.release
        raise ex
      end
    end

    private def take_nullable_utf8_view(
      array : Utf8ViewArray,
      indices : Array(Int32),
      pool : MemoryPool,
    ) : Utf8ViewArray
      out_views, out_valid = take_nullable_views_buffer(array, indices, pool)
      Utf8ViewArray.new(out_views, array.data_buffers.map(&.retain), indices.size, out_valid)
    end

    private def take_nullable_binary_view(
      array : BinaryViewArray,
      indices : Array(Int32),
      pool : MemoryPool,
    ) : BinaryViewArray
      out_views, out_valid = take_nullable_views_buffer(array, indices, pool)
      BinaryViewArray.new(out_views, array.data_buffers.map(&.retain), indices.size, out_valid)
    end

    private def take_nullable_views_buffer(
      array : Utf8ViewArray | BinaryViewArray,
      indices : Array(Int32),
      pool : MemoryPool,
    ) : {AlignedBuffer, ValidityBitmap?}
      out_len = indices.size
      idx_ptr = indices.to_unsafe
      out_views = AlignedBuffer.allocate(out_len.to_i64 * sizeof(StringView), pool: pool, zero: true)
      out_ptr = out_views.as_ptr(StringView)
      src_ptr = array.views_ptr
      src_valid = array.validity
      vb = ValidityBitmapBuilder.new(out_len, pool: pool)
      begin
        out_len.times do |i|
          idx = idx_ptr[i]
          if idx < 0 || (src_valid && src_valid.null?(idx))
            vb.append(false)
          else
            out_ptr[i] = src_ptr[idx]
            vb.append(true)
          end
        end
        {out_views, vb.finish}
      rescue ex
        vb.release
        out_views.release
        raise ex
      end
    end

    private def take_nullable_decimal128(
      array : Decimal128Array,
      indices : Array(Int32),
      pool : MemoryPool,
    ) : Decimal128Array
      out_len = indices.size
      idx_ptr = indices.to_unsafe
      out_buf = AlignedBuffer.allocate(out_len.to_i64 * Decimal128Array::BYTE_WIDTH, pool: pool, zero: true)
      out_ptr = out_buf.as_ptr(Int128)
      src_ptr = array.values_ptr
      src_valid = array.validity
      vb = ValidityBitmapBuilder.new(out_len, pool: pool)
      begin
        out_len.times do |i|
          idx = idx_ptr[i]
          if idx < 0 || (src_valid && src_valid.null?(idx))
            vb.append(false)
          else
            out_ptr[i] = src_ptr[idx]
            vb.append(true)
          end
        end
        Decimal128Array.new(out_buf, out_len, vb.finish, array.data_type)
      rescue ex
        vb.release
        out_buf.release
        raise ex
      end
    end

    private def take_nullable_interval(
      array : IntervalArray,
      indices : Array(Int32),
      pool : MemoryPool,
    ) : IntervalArray
      out_len = indices.size
      idx_ptr = indices.to_unsafe
      bw = array.byte_width
      out_buf = AlignedBuffer.allocate(out_len.to_i64 * bw, pool: pool, zero: true)
      src_valid = array.validity
      vb = ValidityBitmapBuilder.new(out_len, pool: pool)
      begin
        case array.unit
        when .year_month?
          op = out_buf.as_ptr(Int32)
          sp = array.year_month_ptr
          out_len.times do |i|
            idx = idx_ptr[i]
            if idx < 0 || (src_valid && src_valid.null?(idx))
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
            if idx < 0 || (src_valid && src_valid.null?(idx))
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
            if idx < 0 || (src_valid && src_valid.null?(idx))
              vb.append(false)
            else
              op[i] = sp[idx]
              vb.append(true)
            end
          end
        end
        IntervalArray.new(out_buf, out_len, vb.finish, array.data_type)
      rescue ex
        vb.release
        out_buf.release
        raise ex
      end
    end

    private def take_nullable_constant(
      array : ConstantArray,
      indices : Array(Int32),
      pool : MemoryPool,
    ) : ColumnArray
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
      out_len = indices.size
      src_valid = array.validity
      vb = ValidityBitmapBuilder.new(out_len, pool: pool)
      out_len.times do |i|
        idx = indices[i]
        vb.append(idx >= 0 && (src_valid.nil? || src_valid.valid?(idx)))
      end
      out_valid = vb.finish
      new_keys = begin
        take_nullable_primitive(array.keys, indices, pool)
      rescue ex
        out_valid.try(&.release)
        raise ex
      end
      DictionaryArray.new(new_keys, array.values.retain, out_valid, array.data_type)
    end

    def take_list(
      array : ListArray,
      sel : SelectionVector,
      pool : MemoryPool = MemoryPool.default,
    ) : ListArray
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
      out_len = sel.length
      sel_ptr = sel.indices_ptr
      out_valid = if src_valid = array.validity
                    vb = ValidityBitmapBuilder.new(out_len, pool: pool)
                    out_len.times { |i| vb.append(src_valid.valid?(sel_ptr[i].to_i32)) }
                    vb.finish
                  else
                    nil
                  end
      new_children = Array(ColumnArray).new(array.children.size)
      begin
        array.children.each { |c| new_children << take(c, sel, pool) }
        StructArray.new(array.field_names.dup, new_children, out_len, out_valid, array.data_type)
      rescue ex
        new_children.each(&.release)
        out_valid.try(&.release)
        raise ex
      end
    end

    private def take_nullable_list(
      array : ListArray,
      indices : Array(Int32),
      pool : MemoryPool,
    ) : ListArray
      out_len = indices.size
      child_indices = [] of UInt32
      builder = ListArrayBuilder.new(out_len, pool: pool)
      begin
        out_len.times do |i|
          idx = indices[i]
          if idx < 0 || array.null?(idx)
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
      out_len = indices.size
      child_indices = [] of UInt32
      builder = MapArrayBuilder.new(out_len, pool: pool)
      begin
        out_len.times do |i|
          idx = indices[i]
          if idx < 0 || array.null?(idx)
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
      out_len = indices.size
      src_valid = array.validity
      vb = ValidityBitmapBuilder.new(out_len, pool: pool)
      out_len.times do |i|
        idx = indices[i]
        vb.append(idx >= 0 && (src_valid.nil? || src_valid.valid?(idx)))
      end
      out_valid = vb.finish
      new_children = Array(ColumnArray).new(array.children.size)
      begin
        array.children.each { |c| new_children << take_nullable(c, indices, pool) }
        StructArray.new(array.field_names.dup, new_children, out_len, out_valid, array.data_type)
      rescue ex
        new_children.each(&.release)
        out_valid.try(&.release)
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
      when {NullColumnArray, NullColumnArray} then NullColumnArray.new(len)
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

    private def zip_primitive(
      mask : BooleanArray,
      truthy : PrimitiveArray(T),
      falsy : PrimitiveArray(T),
      pool : MemoryPool,
    ) : PrimitiveArray(T) forall T
      len = mask.length
      out_buf = AlignedBuffer.allocate(len.to_i64 * sizeof(T), pool: pool, zero: false)
      out_ptr = out_buf.as_ptr(T)
      t_ptr = truthy.values_ptr
      f_ptr = falsy.values_ptr
      vb = ValidityBitmapBuilder.new(len, pool: pool)
      begin
        len.times do |i|
          if mask.valid?(i) && mask.raw_value(i)
            if truthy.valid?(i)
              out_ptr[i] = t_ptr[i]
              vb.append(true)
            else
              out_ptr[i] = T.zero
              vb.append(false)
            end
          else
            if falsy.valid?(i)
              out_ptr[i] = f_ptr[i]
              vb.append(true)
            else
              out_ptr[i] = T.zero
              vb.append(false)
            end
          end
        end
        PrimitiveArray(T).new(out_buf, len, vb.finish, truthy.data_type)
      rescue ex
        vb.release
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
      val_buf = AlignedBuffer.allocate(words.to_i64 * 8, pool: pool, zero: true)
      val_ptr = val_buf.data_ptr
      vb = ValidityBitmapBuilder.new(len, pool: pool)
      begin
        len.times do |i|
          if mask.valid?(i) && mask.raw_value(i)
            if truthy.valid?(i)
              val_ptr[i >> 3] |= (1_u8 << (i & 7)) if truthy.raw_value(i)
              vb.append(true)
            else
              vb.append(false)
            end
          else
            if falsy.valid?(i)
              val_ptr[i >> 3] |= (1_u8 << (i & 7)) if falsy.raw_value(i)
              vb.append(true)
            else
              vb.append(false)
            end
          end
        end
        BooleanArray.new(ValidityBitmap.new(val_buf, 0, len), vb.finish, len)
      rescue ex
        vb.release
        val_buf.release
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
      Utf8ViewArray.new(out_views, data_bufs, mask.length, out_valid)
    end

    private def zip_binary_view(
      mask : BooleanArray,
      truthy : BinaryViewArray,
      falsy : BinaryViewArray,
      pool : MemoryPool,
    ) : BinaryViewArray
      out_views, data_bufs, out_valid = zip_views(mask, truthy, falsy, pool)
      BinaryViewArray.new(out_views, data_bufs, mask.length, out_valid)
    end

    private def zip_views(
      mask : BooleanArray,
      truthy : Utf8ViewArray | BinaryViewArray,
      falsy : Utf8ViewArray | BinaryViewArray,
      pool : MemoryPool,
    ) : {AlignedBuffer, Array(AlignedBuffer), ValidityBitmap?}
      len = mask.length
      out_views = AlignedBuffer.allocate(len.to_i64 * sizeof(StringView), pool: pool, zero: true)
      out_ptr = out_views.as_ptr(StringView)
      t_ptr = truthy.views_ptr
      f_ptr = falsy.views_ptr
      f_buf_shift = truthy.data_buffers.size
      vb = ValidityBitmapBuilder.new(len, pool: pool)
      begin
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
        data_bufs = Array(AlignedBuffer).new(truthy.data_buffers.size + falsy.data_buffers.size)
        truthy.data_buffers.each { |b| data_bufs << b.retain }
        falsy.data_buffers.each { |b| data_bufs << b.retain }
        {out_views, data_bufs, vb.finish}
      rescue ex
        vb.release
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
      unless truthy.data_type == falsy.data_type
        raise TypeError.new("zip Decimal128 type mismatch: #{truthy.data_type} vs #{falsy.data_type}")
      end
      len = mask.length
      out_buf = AlignedBuffer.allocate(len.to_i64 * Decimal128Array::BYTE_WIDTH, pool: pool, zero: true)
      out_ptr = out_buf.as_ptr(Int128)
      t_ptr = truthy.values_ptr
      f_ptr = falsy.values_ptr
      vb = ValidityBitmapBuilder.new(len, pool: pool)
      begin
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
        Decimal128Array.new(out_buf, len, vb.finish, truthy.data_type)
      rescue ex
        vb.release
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
      unless truthy.data_type == falsy.data_type
        raise TypeError.new("zip Interval type mismatch: #{truthy.data_type} vs #{falsy.data_type}")
      end
      len = mask.length
      bw = truthy.byte_width
      out_buf = AlignedBuffer.allocate(len.to_i64 * bw, pool: pool, zero: true)
      vb = ValidityBitmapBuilder.new(len, pool: pool)
      begin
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
        IntervalArray.new(out_buf, len, vb.finish, truthy.data_type)
      rescue ex
        vb.release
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
      f_shift = truthy.values.length
      child_indices = [] of UInt32
      builder = ListArrayBuilder.new(len, pool: pool)
      begin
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
        builder.release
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
      f_shift = truthy.entries.length
      child_indices = [] of UInt32
      builder = MapArrayBuilder.new(len, pool: pool)
      begin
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
        builder.release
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
      vb = ValidityBitmapBuilder.new(len, pool: pool)
      len.times do |i|
        if mask.valid?(i) && mask.raw_value(i)
          vb.append(truthy.valid?(i))
        else
          vb.append(falsy.valid?(i))
        end
      end
      out_valid = vb.finish
      new_children = Array(ColumnArray).new(truthy.children.size)
      begin
        truthy.children.size.times do |ci|
          new_children << zip(mask, truthy.children[ci], falsy.children[ci], pool)
        end
        StructArray.new(truthy.field_names.dup, new_children, len, out_valid, truthy.data_type)
      rescue ex
        new_children.each(&.release)
        out_valid.try(&.release)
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
      f_shift = truthy.values.length
      keys_buf = begin
        AlignedBuffer.allocate(len.to_i64 * sizeof(Int32), pool: pool, zero: true)
      rescue ex
        combined_vals.release
        raise ex
      end
      vb = ValidityBitmapBuilder.new(len, pool: pool)
      begin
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
        keys_arr = Int32Array.new(keys_buf, len, nil)
        DictionaryArray.new(keys_arr, combined_vals, vb.finish, truthy.data_type)
      rescue ex
        vb.release
        keys_buf.release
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
      begin
        batch.columns.each { |col| new_cols << take(col, sel, pool) }
        new_ops = batch.ops.try { |o| take_primitive(o, sel, pool) }
        RecordBatch.new(batch.schema, new_cols, sel.length, nil, new_ops)
      rescue ex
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

      tc = mask.true_count
      return batch.retain if tc == batch.row_count

      sel = SelectionVector.from_boolean_array(mask, pool)
      begin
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
