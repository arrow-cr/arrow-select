require "arrow-array"
require "./gather"

module Arrow
  # Vectorized selection, gather (`take` / `take_nullable`), filtering,
  # conditional `zip` / `if_then_else`, compaction, and concatenation kernels
  # operating on off-GC `Arrow::ColumnArray`s and `Arrow::RecordBatch`es.
  #
  # ```
  # pool = Arrow::MemoryPool.new
  # vals = Arrow::Int64Array.from_values([10_i64, 20_i64, 30_i64], pool: pool)
  # sel = Arrow::SelectionVector.from_indices([2_u32, 0_u32], pool: pool)
  # gathered = Arrow::Kernels.take(vals, sel, pool: pool).as(Arrow::Int64Array)
  # gathered.to_a # => [30_i64, 10_i64]
  # gathered.release
  # sel.release
  # vals.release
  # ```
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
      when Float16Array    then take_primitive(array, sel, pool)
      when Int256Array     then take_primitive(array, sel, pool)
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
      when FixedSizeBinaryArray then take_fixed_size_binary(array, sel, pool)
      else
        array.ensure_readable
        validate_selection!(sel, array.length)
        taken = case array
                when FixedSizeListArray then take_short_lists(array, sel, pool)
                when ListViewArray      then take_list_views(array, sel, pool)
                end
        taken || RowRanges.of(sel, pool) { |ranges| copy_ranges([array] of ColumnArray, ranges, pool) }
      end
    end

    # Lists of up to this many elements are gathered element by element, unless the
    # elements have a fixed width.
    private SHORT_LIST = 8

    # Widest list, in bytes, copied as a single value.
    private WIDEST_BLOCK = 1 << 16

    # Gathers lists without going through ranges, or returns nil if ranges suit them better.
    private def take_short_lists(array : FixedSizeListArray, sel : SelectionVector, pool : MemoryPool) : ColumnArray?
      child = array.values
      size = array.list_size
      total = sel.length.to_i64 * size
      raise OverflowError.new("#{total} list elements exceed Int32::MAX") if total > Int32::MAX
      return if size == 0
      child.ensure_readable

      Handles.collect do |handles|
        case child
        when PrimitiveArray, Decimal128Array, IntervalArray, FixedSizeBinaryArray
          source, width = fixed_values(child)
          next if width.to_i64 * size > WIDEST_BLOCK
          values = handles.add(take_bytes(source, width * size, sel, pool))
          child_validity = handles.add(take_list_validity(child, size, sel, pool))
          elements = fixed_array(child, values, total.to_i32, child_validity)
        else
          next if size > SHORT_LIST
          repeated = repeat_selection(sel, size, pool)
          begin
            elements = take(child, repeated, pool)
          ensure
            repeated.release
          end
          handles.add(elements)
        end
        FixedSizeListArray.new(elements, size, sel.length, handles.add(take_validity(array, sel, pool)), array.data_type)
      end
    end

    # The elements of the lists of `size` elements in `sel`.
    private def repeat_selection(sel : SelectionVector, size : Int32, pool : MemoryPool) : SelectionVector
      length = sel.length
      buffer = AlignedBuffer.allocate(length.to_i64 * size * sizeof(UInt32), pool: pool)
      target = buffer.as_ptr(UInt32)
      indices = sel.indices_ptr
      length.times do |i|
        first = indices[i] &* size
        size.times { |k| target[k] = first &+ k }
        target += size
      end
      SelectionVector.new(buffer, length * size)
    ensure
      Arrow.keep_alive(sel)
    end

    # The validity of the elements of the lists in `sel`, or nil if none is null.
    private def take_list_validity(child : ColumnArray, size : Int32, sel : SelectionVector, pool : MemoryPool) : ValidityBitmap?
      return unless child.null_count > 0 && (validity = child.validity)
      total = sel.length * size
      buffer = AlignedBuffer.allocate(ValidityBitmap.words_for_bits(total).to_i64 * 8, pool: pool)
      bits = BitGatherer.new(buffer)
      indices = sel.indices_ptr
      sel.length.times { |i| bits.copy(validity, indices[i].to_i32! &* size, size) }
      bits.finish
      return ValidityBitmap.new(buffer, 0, total) if bits.any_unset?
      buffer.release
      nil
    ensure
      Arrow.keep_alive(sel)
    end

    # Gathers list views that go on using the elements where they are. Returns nil if too few
    # of the elements would be in use, or if a view lies outside of them.
    private def take_list_views(array : ListViewArray, sel : SelectionVector, pool : MemoryPool) : ColumnArray?
      length = sel.length
      indices = sel.indices_ptr
      from = array.offsets_ptr
      counts = array.sizes_ptr
      child_length = array.values.length.to_i64
      nulls = array.null_count == 0 ? nil : array.validity

      Handles.collect do |handles|
        offsets = handles.add(AlignedBuffer.allocate(length.to_i64 * sizeof(Int32), pool: pool, zero: false))
        sizes = handles.add(AlignedBuffer.allocate(length.to_i64 * sizeof(Int32), pool: pool, zero: false))
        offsets_ptr = offsets.as_ptr(Int32)
        sizes_ptr = sizes.as_ptr(Int32)
        live = 0_i64
        outside = 0_i64
        i = 0
        while i < length
          row = indices[i]
          offset = from[row]
          count = counts[row]
          offset = count = 0 if nulls && nulls.null?(row.to_i32!)
          offsets_ptr[i] = offset
          sizes_ptr[i] = count
          live &+= count
          # Negative if any of the three is.
          outside |= offset.to_i64 | count | (child_length &- offset &- count)
          i &+= 1
        end
        if outside < 0 || live < (child_length + 3) // 4
          handles.release
          next
        end
        ListViewArray.new(offsets, sizes, handles.add(array.values.retain), length, handles.add(take_validity(array, sel, pool)), array.data_type)
      end
    ensure
      Arrow.keep_alive(sel, array)
    end

    # Gathers elements from a `PrimitiveArray(T)` at the row indices in `sel`.
    def take_primitive(
      array : PrimitiveArray(T),
      sel : SelectionVector,
      pool : MemoryPool = MemoryPool.default,
    ) : PrimitiveArray(T) forall T
      array.ensure_readable
      validate_selection!(sel, array.length)
      out_len = sel.length
      out_buf = AlignedBuffer.allocate(out_len.to_i64 * sizeof(T).to_i64, pool: pool, zero: false)
      out_ptr = out_buf.as_ptr(T)
      src_ptr = array.values_ptr
      sel_ptr = sel.indices_ptr
      out_valid : ValidityBitmap? = nil

      if (src_valid = array.validity) && array.null_count > 0
        words = ValidityBitmap.words_for_bits(out_len)
        valid_buf : AlignedBuffer? = nil
        begin
          valid_buf = AlignedBuffer.allocate(words.to_i64 * 8_i64, pool: pool, zero: true)
          valid_words = valid_buf.as_ptr(UInt64)
          sv_ptr = src_valid.buffer.data_ptr
          sv_off = src_valid.bit_offset.to_i64
          full_words = out_len >> 6
          rem = out_len & 63
          all_valid_acc = UInt64::MAX

          if sv_off == 0_i64
            full_words.times do |w|
              base = w << 6
              nw = 0_u64
              64.times do |bit|
                idx = sel_ptr[base + bit].to_i32
                vbit = ((sv_ptr[idx >> 3] >> (idx & 7)) & 1_u8).to_u64
                out_ptr[base + bit] = src_ptr[idx]
                nw |= (vbit << bit)
              end
              valid_words[w] = nw
              all_valid_acc &= nw
            end
            if rem > 0
              base = full_words << 6
              nw = 0_u64
              rem.times do |bit|
                idx = sel_ptr[base + bit].to_i32
                vbit = ((sv_ptr[idx >> 3] >> (idx & 7)) & 1_u8).to_u64
                out_ptr[base + bit] = src_ptr[idx]
                nw |= (vbit << bit)
              end
              valid_words[full_words] = nw
              mask = (1_u64 << rem) - 1_u64
              all_valid_acc &= (nw | ~mask)
            end
          else
            full_words.times do |w|
              base = w << 6
              nw = 0_u64
              64.times do |bit|
                idx = sel_ptr[base + bit].to_i32
                bidx = sv_off + idx.to_i64
                vbit = ((sv_ptr[bidx >> 3] >> (bidx & 7_i64)) & 1_u8).to_u64
                out_ptr[base + bit] = src_ptr[idx]
                nw |= (vbit << bit)
              end
              valid_words[w] = nw
              all_valid_acc &= nw
            end
            if rem > 0
              base = full_words << 6
              nw = 0_u64
              rem.times do |bit|
                idx = sel_ptr[base + bit].to_i32
                bidx = sv_off + idx.to_i64
                vbit = ((sv_ptr[bidx >> 3] >> (bidx & 7_i64)) & 1_u8).to_u64
                out_ptr[base + bit] = src_ptr[idx]
                nw |= (vbit << bit)
              end
              valid_words[full_words] = nw
              mask = (1_u64 << rem) - 1_u64
              all_valid_acc &= (nw | ~mask)
            end
          end

          if all_valid_acc == UInt64::MAX
            valid_buf.release
            valid_buf = nil
          else
            vb_buf = valid_buf
            valid_buf = nil
            out_valid = ValidityBitmap.new(vb_buf, 0, out_len)
          end
          PrimitiveArray(T).new(out_buf, out_len, out_valid, array.data_type)
        rescue ex
          out_valid.try(&.release)
          valid_buf.try(&.release)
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
    ensure
      Arrow.keep_alive(sel, array)
    end

    # Gathers bits and validity from a `BooleanArray` at the row indices in `sel`.
    def take_boolean(
      array : BooleanArray,
      sel : SelectionVector,
      pool : MemoryPool = MemoryPool.default,
    ) : BooleanArray
      array.ensure_readable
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
    ensure
      Arrow.keep_alive(sel)
    end

    # Gathers views from a `Utf8ViewArray` at the row indices in `sel`,
    # retaining or compacting referenced out-of-line data buffers.
    def take_utf8_view(
      array : Utf8ViewArray,
      sel : SelectionVector,
      pool : MemoryPool = MemoryPool.default,
    ) : Utf8ViewArray
      array.ensure_readable
      validate_selection!(sel, array.length)
      out_views, out_valid, data_bufs = take_views_with_buffers(array, sel, pool)
      begin
        Utf8ViewArray.new(out_views, data_bufs, sel.length, out_valid)
      rescue ex
        data_bufs.each(&.release)
        out_valid.try(&.release)
        out_views.release
        raise ex
      end
    end

    # Gathers views from a `BinaryViewArray` at the row indices in `sel`,
    # retaining or compacting referenced out-of-line data buffers.
    def take_binary_view(
      array : BinaryViewArray,
      sel : SelectionVector,
      pool : MemoryPool = MemoryPool.default,
    ) : BinaryViewArray
      array.ensure_readable
      validate_selection!(sel, array.length)
      out_views, out_valid, data_bufs = take_views_with_buffers(array, sel, pool)
      begin
        BinaryViewArray.new(out_views, data_bufs, sel.length, out_valid)
      rescue ex
        data_bufs.each(&.release)
        out_valid.try(&.release)
        out_views.release
        raise ex
      end
    end

    # Gathers elements from a `Decimal128Array` at the row indices in `sel`.
    def take_decimal128(
      array : Decimal128Array,
      sel : SelectionVector,
      pool : MemoryPool = MemoryPool.default,
    ) : Decimal128Array
      array.ensure_readable
      validate_selection!(sel, array.length)
      Handles.collect do |handles|
        values = handles.add(take_bytes(array.values.data_ptr, Decimal128Array::BYTE_WIDTH, sel, pool))
        Decimal128Array.new(values, sel.length, handles.add(take_validity(array, sel, pool)), array.data_type)
      end
    ensure
      Arrow.keep_alive(array)
    end

    # Gathers elements from an `IntervalArray` at the row indices in `sel`.
    def take_interval(
      array : IntervalArray,
      sel : SelectionVector,
      pool : MemoryPool = MemoryPool.default,
    ) : IntervalArray
      array.ensure_readable
      validate_selection!(sel, array.length)
      Handles.collect do |handles|
        values = handles.add(take_bytes(array.values.data_ptr, array.byte_width.to_i32, sel, pool))
        IntervalArray.new(values, sel.length, handles.add(take_validity(array, sel, pool)), array.data_type)
      end
    ensure
      Arrow.keep_alive(array)
    end

    # Gathers values from a `FixedSizeBinaryArray` at the row indices in `sel`.
    def take_fixed_size_binary(
      array : FixedSizeBinaryArray,
      sel : SelectionVector,
      pool : MemoryPool = MemoryPool.default,
    ) : FixedSizeBinaryArray
      array.ensure_readable
      validate_selection!(sel, array.length)
      Handles.collect do |handles|
        values = handles.add(take_bytes(array.values_ptr, array.byte_width, sel, pool))
        FixedSizeBinaryArray.new(values, sel.length, handles.add(take_validity(array, sel, pool)), array.data_type)
      end
    ensure
      Arrow.keep_alive(array)
    end

    # The values of the rows in `sel`, `width` bytes each.
    private def take_bytes(values : Pointer(UInt8), width : Int32, sel : SelectionVector, pool : MemoryPool) : AlignedBuffer
      length = sel.length
      indices = sel.indices_ptr
      result = AlignedBuffer.allocate(length.to_i64 * width, pool: pool)
      {% begin %}
      case width
      {% for size in [1, 2, 4, 8, 16, 32] %}
      when {{size}}
        source = values.as(Pointer(StaticArray(UInt8, {{size}})))
        target = result.as_ptr(StaticArray(UInt8, {{size}}))
        length.times { |i| target[i] = source[indices[i]] }
      {% end %}
      else
        to = result.data_ptr
        length.times { |i| (to + i.to_i64 &* width).copy_from(values + indices[i].to_i64 &* width, width) }
      end
      {% end %}
      result
    ensure
      Arrow.keep_alive(sel)
    end

    # The validity of the rows in `sel`, or nil if none is null.
    private def take_validity(array : ColumnArray, sel : SelectionVector, pool : MemoryPool) : ValidityBitmap?
      return nil unless (validity = array.validity) && validity.null_count > 0
      length = sel.length
      indices = sel.indices_ptr
      buffer = AlignedBuffer.allocate(ValidityBitmap.words_for_bits(length).to_i64 * 8, pool: pool)
      words = buffer.as_ptr(UInt64)
      bits = validity.buffer.data_ptr
      offset = validity.bit_offset.to_i64
      any_null = false
      row = 0
      while row < length
        count = Math.min(length &- row, 64)
        word = 0_u64
        count.times do |bit|
          position = offset &+ indices[row &+ bit]
          word |= ((bits[position >> 3] >> (position & 7)) & 1).to_u64 << bit
        end
        words[row >> 6] = word
        any_null ||= word != UInt64::MAX >> (64 &- count)
        row &+= count
      end
      return ValidityBitmap.new(buffer, 0, length) if any_null
      buffer.release
      nil
    ensure
      Arrow.keep_alive(sel, array)
    end

    # Gathers keys from a `DictionaryArray` at the row indices in `sel`,
    # retaining the shared dictionary values array zero-copy.
    def take_dictionary(
      array : DictionaryArray,
      sel : SelectionVector,
      pool : MemoryPool = MemoryPool.default,
    ) : DictionaryArray
      array.ensure_readable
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
    ensure
      Arrow.keep_alive(sel)
    end

    # Gathers elements using signed indices where `-1` (any negative index) produces SQL `NULL`
    # (used for Left / Right / Full outer joins). Raises `IndexOutOfBoundsError` if any index >= `array.length`.
    def take_nullable(
      array : ColumnArray,
      indices : Array(Int32),
      pool : MemoryPool = MemoryPool.default,
    ) : ColumnArray
      array.ensure_readable
      case array
      when Int8Array       then take_nullable_primitive(array, indices, pool)
      when Int16Array      then take_nullable_primitive(array, indices, pool)
      when Int32Array      then take_nullable_primitive(array, indices, pool)
      when Int64Array      then take_nullable_primitive(array, indices, pool)
      when UInt8Array      then take_nullable_primitive(array, indices, pool)
      when UInt16Array     then take_nullable_primitive(array, indices, pool)
      when UInt32Array     then take_nullable_primitive(array, indices, pool)
      when UInt64Array     then take_nullable_primitive(array, indices, pool)
      when Float16Array    then take_nullable_primitive(array, indices, pool)
      when Int256Array     then take_nullable_primitive(array, indices, pool)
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
      when StructArray     then take_nullable_struct(array, indices, pool)
      when DictionaryArray then take_nullable_dictionary(array, indices, pool)
      else
        validate_nullable_indices!(indices, array.length)
        RowRanges.of(indices, pool) { |ranges| copy_ranges([array] of ColumnArray, ranges, pool) }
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
      # Tight branchless max reduction so LLVM auto-vectorizes with NEON umax.4s
      max_idx = 0_u32
      i = 0
      while i < out_len
        idx = sel_ptr[i]
        max_idx = idx if idx > max_idx
        i += 1
      end
      if max_idx >= limit
        j = 0
        while j < out_len
          idx = sel_ptr[j]
          if idx >= limit
            raise IndexOutOfBoundsError.new(
              "SelectionVector index #{idx} out of bounds for array length #{array_len}"
            )
          end
          j += 1
        end
      end
    ensure
      Arrow.keep_alive(sel)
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
    ensure
      Arrow.keep_alive(indices)
    end

    # Single-pass gather of views + live outline byte / buffer usage tracking.
    private def take_views_with_buffers(
      array : Utf8ViewArray | BinaryViewArray,
      sel : SelectionVector,
      pool : MemoryPool,
    ) : {AlignedBuffer, ValidityBitmap?, Array(AlignedBuffer)}
      out_len = sel.length
      src_bufs = array.data_buffers
      nbufs = src_bufs.size
      if out_len == 0
        return {AlignedBuffer.allocate(0_i64, pool: pool, zero: false), nil, [] of AlignedBuffer}
      end

      out_views = AlignedBuffer.allocate(out_len.to_i64 * sizeof(StringView).to_i64, pool: pool, zero: false)
      out_ptr = out_views.as_ptr(StringView)
      src_ptr = array.views_ptr
      sel_ptr = sel.indices_ptr

      out_valid : ValidityBitmap? = nil
      data_bufs : Array(AlignedBuffer)? = nil

      begin
        # Fast path: non-null source views
        if (src_valid = array.validity).nil? || array.null_count == 0
          out128 = out_views.as_ptr(UInt128)
          src128 = array.views.as_ptr(UInt128)

          if nbufs == 0
            # Pure inline views: pure 8-unrolled 128-bit gather, zero buffer tracking
            i = 0
            limit = out_len - 7
            while i < limit
              out128[i] = src128[sel_ptr[i]]
              out128[i + 1] = src128[sel_ptr[i + 1]]
              out128[i + 2] = src128[sel_ptr[i + 2]]
              out128[i + 3] = src128[sel_ptr[i + 3]]
              out128[i + 4] = src128[sel_ptr[i + 4]]
              out128[i + 5] = src128[sel_ptr[i + 5]]
              out128[i + 6] = src128[sel_ptr[i + 6]]
              out128[i + 7] = src128[sel_ptr[i + 7]]
              i += 8
            end
            while i < out_len
              out128[i] = src128[sel_ptr[i]]
              i += 1
            end
            return {out_views, nil, [] of AlignedBuffer}
          elsif nbufs <= 64
            used_mask = 0_u64
            live_outline_bytes = 0_i64
            nbufs_u32 = nbufs.to_u32
            bad_bi = 0_u32
            i = 0
            limit = out_len - 3
            while i < limit
              v0 = src_ptr[sel_ptr[i]]
              v1 = src_ptr[sel_ptr[i + 1]]
              v2 = src_ptr[sel_ptr[i + 2]]
              v3 = src_ptr[sel_ptr[i + 3]]
              out_ptr[i] = v0
              out_ptr[i + 1] = v1
              out_ptr[i + 2] = v2
              out_ptr[i + 3] = v3

              o0 = v0.length > StringView::INLINE_MAX_LEN
              o1 = v1.length > StringView::INLINE_MAX_LEN
              o2 = v2.length > StringView::INLINE_MAX_LEN
              o3 = v3.length > StringView::INLINE_MAX_LEN

              b0 = o0 ? v0.buffer_index.to_u32! : 0_u32
              b1 = o1 ? v1.buffer_index.to_u32! : 0_u32
              b2 = o2 ? v2.buffer_index.to_u32! : 0_u32
              b3 = o3 ? v3.buffer_index.to_u32! : 0_u32

              bad_bi |= (b0 >= nbufs_u32 ? 1_u32 : 0_u32) | (b1 >= nbufs_u32 ? 1_u32 : 0_u32) |
                        (b2 >= nbufs_u32 ? 1_u32 : 0_u32) | (b3 >= nbufs_u32 ? 1_u32 : 0_u32)

              used_mask |= ((o0 ? 1_u64 : 0_u64) << (b0 & 63_u32)) |
                           ((o1 ? 1_u64 : 0_u64) << (b1 & 63_u32)) |
                           ((o2 ? 1_u64 : 0_u64) << (b2 & 63_u32)) |
                           ((o3 ? 1_u64 : 0_u64) << (b3 & 63_u32))

              live_outline_bytes += (o0 ? v0.length.to_i64 : 0_i64) + (o1 ? v1.length.to_i64 : 0_i64) +
                                    (o2 ? v2.length.to_i64 : 0_i64) + (o3 ? v3.length.to_i64 : 0_i64)
              i += 4
            end
            while i < out_len
              v = src_ptr[sel_ptr[i]]
              out_ptr[i] = v
              is_out = v.length > StringView::INLINE_MAX_LEN
              bi = is_out ? v.buffer_index.to_u32! : 0_u32
              bad_bi |= (bi >= nbufs_u32) ? 1_u32 : 0_u32
              used_mask |= (is_out ? 1_u64 : 0_u64) << (bi & 63_u32)
              live_outline_bytes += is_out ? v.length.to_i64 : 0_i64
              i += 1
            end
            if bad_bi != 0_u32
              out_len.times do |j|
                v = out_ptr[j]
                if v.length > StringView::INLINE_MAX_LEN && v.buffer_index.to_u32! >= nbufs_u32
                  raise IndexOutOfBoundsError.new("StringView buffer_index #{v.buffer_index} out of bounds for #{nbufs} data buffers")
                end
              end
            end
            data_bufs = finalize_view_data_buffers_with_mask(out_views, nil, out_len, src_bufs, used_mask, live_outline_bytes, pool)
            return {out_views, nil, data_bufs}
          else
            used = Array(Bool).new(nbufs + 1, false)
            used_ptr = used.to_unsafe
            live_outline_bytes = 0_i64
            nbufs_u32 = nbufs.to_u32
            bad_bi = 0_u32
            i = 0
            while i < out_len
              idx = sel_ptr[i]
              v = src_ptr[idx]
              out128[i] = src128[idx]
              is_out = v.length > StringView::INLINE_MAX_LEN
              bi = is_out ? v.buffer_index.to_u32! : 0_u32
              in_range = bi < nbufs_u32
              bad_bi |= in_range ? 0_u32 : 1_u32
              used_ptr[(is_out && in_range) ? bi : nbufs_u32] = true
              live_outline_bytes += is_out ? v.length.to_i64 : 0_i64
              i += 1
            end
            if bad_bi != 0_u32
              out_len.times do |j|
                v = out_ptr[j]
                if v.length > StringView::INLINE_MAX_LEN && v.buffer_index.to_u32! >= nbufs_u32
                  raise IndexOutOfBoundsError.new("StringView buffer_index #{v.buffer_index} out of bounds for #{nbufs} data buffers")
                end
              end
            end
            data_bufs = finalize_view_data_buffers_with_used(out_views, nil, out_len, src_bufs, used, live_outline_bytes, pool)
            return {out_views, nil, data_bufs}
          end
        end

        # Nullable source views: word-wise validity packing + single-pass usage tracking
        words = ValidityBitmap.words_for_bits(out_len)
        valid_buf = AlignedBuffer.allocate(words.to_i64 * 8_i64, pool: pool, zero: true)
        begin
          valid_words = valid_buf.as_ptr(UInt64)
          sv_ptr = src_valid.buffer.data_ptr
          sv_off = src_valid.bit_offset.to_i64
          used = nbufs > 0 ? Array(Bool).new(nbufs, false) : nil
          used_ptr = used ? used.to_unsafe : Pointer(Bool).null
          nbufs_u32 = nbufs.to_u32
          live_outline_bytes = 0_i64
          all_valid_acc = UInt64::MAX
          full_words = out_len >> 6
          rem = out_len & 63

          full_words.times do |w|
            base = w << 6
            nw = 0_u64
            64.times do |bit|
              idx = sel_ptr[base + bit].to_i32
              bidx = sv_off + idx.to_i64
              if ((sv_ptr[bidx >> 3] >> (bidx & 7_i64)) & 1_u8) != 0_u8
                v = src_ptr[idx]
                out_ptr[base + bit] = v
                nw |= (1_u64 << bit)
                if v.length > StringView::INLINE_MAX_LEN
                  bi = v.buffer_index
                  if bi.to_u32! >= nbufs_u32
                    raise IndexOutOfBoundsError.new("StringView buffer_index #{bi} out of bounds for #{nbufs} data buffers")
                  end
                  used_ptr[bi] = true
                  live_outline_bytes += v.length.to_i64
                end
              else
                out_ptr[base + bit] = StringView.new
              end
            end
            valid_words[w] = nw
            all_valid_acc &= nw
          end
          if rem > 0
            base = full_words << 6
            nw = 0_u64
            rem.times do |bit|
              idx = sel_ptr[base + bit].to_i32
              bidx = sv_off + idx.to_i64
              if ((sv_ptr[bidx >> 3] >> (bidx & 7_i64)) & 1_u8) != 0_u8
                v = src_ptr[idx]
                out_ptr[base + bit] = v
                nw |= (1_u64 << bit)
                if v.length > StringView::INLINE_MAX_LEN
                  bi = v.buffer_index
                  if bi.to_u32! >= nbufs_u32
                    raise IndexOutOfBoundsError.new("StringView buffer_index #{bi} out of bounds for #{nbufs} data buffers")
                  end
                  used_ptr[bi] = true
                  live_outline_bytes += v.length.to_i64
                end
              else
                out_ptr[base + bit] = StringView.new
              end
            end
            valid_words[full_words] = nw
            mask = (1_u64 << rem) - 1_u64
            all_valid_acc &= (nw | ~mask)
          end

          if all_valid_acc == UInt64::MAX
            valid_buf.release
          else
            out_valid = ValidityBitmap.new(valid_buf, 0, out_len)
          end
        rescue ex
          valid_buf.release if out_valid.nil?
          raise ex
        end

        data_bufs = if u = used
                      finalize_view_data_buffers_with_used(out_views, out_valid, out_len, src_bufs, u, live_outline_bytes, pool)
                    else
                      [] of AlignedBuffer
                    end
        {out_views, out_valid, data_bufs}
      rescue ex
        data_bufs.try(&.each(&.release))
        out_valid.try(&.release)
        out_views.release
        raise ex
      end
    ensure
      Arrow.keep_alive(array, sel, out_views)
    end

    private def finalize_view_data_buffers_with_mask(
      out_views : AlignedBuffer,
      out_valid : ValidityBitmap?,
      out_len : Int32,
      src_bufs : Array(AlignedBuffer),
      used_mask : UInt64,
      live_outline_bytes : Int64,
      pool : MemoryPool,
    ) : Array(AlignedBuffer)
      return [] of AlignedBuffer if live_outline_bytes == 0_i64

      nbufs = src_bufs.size
      used_count = used_mask.popcount.to_i32
      used_buf_bytes = 0_i64
      m = used_mask
      while m != 0_u64
        bi = m.trailing_zeros_count.to_i32
        used_buf_bytes += src_bufs[bi].byte_length
        m &= m - 1_u64
      end

      if live_outline_bytes <= Int32::MAX && live_outline_bytes * 4_i64 < used_buf_bytes
        return compact_live_outline_views(out_views, out_valid, out_len, src_bufs, live_outline_bytes, pool)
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
        used = Array(Bool).new(nbufs) { |bi| ((used_mask >> bi) & 1_u64) != 0_u64 }
        remap_used_view_buffers(out_views, out_valid, out_len, src_bufs, used, used_count, pool)
      end
    end

    private def finalize_view_data_buffers_with_used(
      out_views : AlignedBuffer,
      out_valid : ValidityBitmap?,
      out_len : Int32,
      src_bufs : Array(AlignedBuffer),
      used : Array(Bool),
      live_outline_bytes : Int64,
      pool : MemoryPool,
    ) : Array(AlignedBuffer)
      return [] of AlignedBuffer if live_outline_bytes == 0_i64

      nbufs = src_bufs.size
      used_count = 0
      used_buf_bytes = 0_i64
      nbufs.times do |bi|
        if used[bi]
          used_count += 1
          used_buf_bytes += src_bufs[bi].byte_length
        end
      end

      if live_outline_bytes <= Int32::MAX && live_outline_bytes * 4_i64 < used_buf_bytes
        return compact_live_outline_views(out_views, out_valid, out_len, src_bufs, live_outline_bytes, pool)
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
        remap_used_view_buffers(out_views, out_valid, out_len, src_bufs, used, used_count, pool)
      end
    end

    private def compact_live_outline_views(
      out_views : AlignedBuffer,
      out_valid : ValidityBitmap?,
      out_len : Int32,
      src_bufs : Array(AlignedBuffer),
      live_outline_bytes : Int64,
      pool : MemoryPool,
    ) : Array(AlignedBuffer)
      out_ptr = out_views.as_ptr(StringView)
      packed = AlignedBuffer.allocate(live_outline_bytes, pool: pool, zero: false)
      begin
        packed_ptr = packed.data_ptr
        pos = 0_i64
        if out_valid
          out_len.times do |i|
            next if out_valid.null?(i)
            v = out_ptr[i]
            if v.length > StringView::INLINE_MAX_LEN
              bytes = StringView.bytes_at(out_ptr + i, src_bufs)
              AlignedLibC.memcpy((packed_ptr + pos).as(Void*), bytes.to_unsafe.as(Void*), v.length.to_u64)
              out_ptr[i] = StringView.new(v.length, v.prefix, 0, pos.to_i32)
              pos += v.length.to_i64
            end
          end
        else
          out_len.times do |i|
            v = out_ptr[i]
            if v.length > StringView::INLINE_MAX_LEN
              bytes = StringView.bytes_at(out_ptr + i, src_bufs)
              AlignedLibC.memcpy((packed_ptr + pos).as(Void*), bytes.to_unsafe.as(Void*), v.length.to_u64)
              out_ptr[i] = StringView.new(v.length, v.prefix, 0, pos.to_i32)
              pos += v.length.to_i64
            end
          end
        end
        [packed]
      rescue ex
        packed.release
        raise ex
      end
    ensure
      Arrow.keep_alive(out_views, packed)
    end

    private def remap_used_view_buffers(
      out_views : AlignedBuffer,
      out_valid : ValidityBitmap?,
      out_len : Int32,
      src_bufs : Array(AlignedBuffer),
      used : Array(Bool),
      used_count : Int32,
      pool : MemoryPool,
    ) : Array(AlignedBuffer)
      out_ptr = out_views.as_ptr(StringView)
      nbufs = src_bufs.size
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
    ensure
      Arrow.keep_alive(out_views)
    end

    # Analyzes surviving out-of-line views in `out_views` and:
    # - Returns empty `data_buffers` when `out_len == 0` or zero outline views survived
    # - Compacts live outline strings into a single buffer when live bytes < 25% of referenced buffer bytes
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

      finalize_view_data_buffers_with_used(out_views, out_valid, out_len, src_bufs, used, live_outline_bytes, pool)
    ensure
      Arrow.keep_alive(out_views)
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
    ensure
      Arrow.keep_alive(indices, array)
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
    ensure
      Arrow.keep_alive(indices)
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
    ensure
      Arrow.keep_alive(indices, out_views, array)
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
    ensure
      Arrow.keep_alive(indices, array)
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
    ensure
      Arrow.keep_alive(indices, array)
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
    ensure
      Arrow.keep_alive(indices)
    end

    # Gathers list rows from a `ListArray` at the row indices in `sel`,
    # rebuilding compacted offsets and child values.
    def take_list(
      array : ListArray,
      sel : SelectionVector,
      pool : MemoryPool = MemoryPool.default,
    ) : ListArray
      array.ensure_readable
      validate_selection!(sel, array.length)
      RowRanges.of(sel, pool) { |ranges| copy_ranges([array] of ColumnArray, ranges, pool).as(ListArray) }
    end

    # Gathers map rows from a `MapArray` at the row indices in `sel`,
    # rebuilding compacted offsets and key/value struct entries.
    def take_map(
      array : MapArray,
      sel : SelectionVector,
      pool : MemoryPool = MemoryPool.default,
    ) : MapArray
      array.ensure_readable
      validate_selection!(sel, array.length)
      RowRanges.of(sel, pool) { |ranges| copy_ranges([array] of ColumnArray, ranges, pool).as(MapArray) }
    end

    # Gathers rows from a `StructArray` and all of its child columns at `sel`.
    def take_struct(
      array : StructArray,
      sel : SelectionVector,
      pool : MemoryPool = MemoryPool.default,
    ) : StructArray
      array.ensure_readable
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
    ensure
      Arrow.keep_alive(sel)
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
    ensure
      Arrow.keep_alive(indices)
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

      {mask, truthy, falsy}.each(&.ensure_readable)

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
      elsif t.is_a?(NullColumnArray) || f.is_a?(NullColumnArray)
        return zip_ranges(mask, t, f, pool)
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
      when {Float16Array, Float16Array}       then zip_primitive(mask, t, f, pool)
      when {Int256Array, Int256Array}         then zip_primitive(mask, t, f, pool)
      when {Float32Array, Float32Array}       then zip_primitive(mask, t, f, pool)
      when {Float64Array, Float64Array}       then zip_primitive(mask, t, f, pool)
      when {BooleanArray, BooleanArray}       then zip_boolean(mask, t, f, pool)
      when {Utf8ViewArray, Utf8ViewArray}     then zip_utf8_view(mask, t, f, pool)
      when {BinaryViewArray, BinaryViewArray} then zip_binary_view(mask, t, f, pool)
      when {Decimal128Array, Decimal128Array} then zip_decimal128(mask, t, f, pool)
      when {IntervalArray, IntervalArray}     then zip_interval(mask, t, f, pool)
      when {StructArray, StructArray}         then zip_struct(mask, t, f, pool)
      when {DictionaryArray, DictionaryArray} then zip_dictionary(mask, t, f, pool)
      else
        zip_ranges(mask, t, f, pool)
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

    # Materializes an O(1)-memory `ConstantArray` into a dense flat `ColumnArray`.
    def materialize_constant(
      array : ConstantArray,
      pool : MemoryPool = MemoryPool.default,
    ) : ColumnArray
      indices = AlignedBuffer.allocate(array.length.to_i64 * sizeof(UInt32), pool: pool, zero: true)
      sel = SelectionVector.new(indices, array.length)
      begin
        take(array.value, sel, pool)
      ensure
        sel.release
      end
    end

    # `zip` by copying the stretches that come from one side. A `NullColumnArray` gives
    # null rows.
    private def zip_ranges(mask : BooleanArray, truthy : ColumnArray, falsy : ColumnArray, pool : MemoryPool) : ColumnArray
      sources = [truthy.as(ColumnArray), falsy.as(ColumnArray)].reject(&.is_a?(NullColumnArray))
      sides = {truthy.is_a?(NullColumnArray) ? RowRange::NULLS : 0, falsy.is_a?(NullColumnArray) ? RowRange::NULLS : sources.size - 1}
      RowRanges.collect(pool) do |ranges|
        mask.length.times do |i|
          side = mask.valid?(i) && mask.raw_value(i) ? sides[0] : sides[1]
          side < 0 ? ranges.add_nulls(1) : ranges.add(side, i, 1)
        end
        copy_ranges(sources, ranges, pool)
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
    ensure
      Arrow.keep_alive(mask, truthy, falsy)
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
    ensure
      Arrow.keep_alive(mask, truthy, falsy)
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

    # Whether one of the views that `selected` picks names a data buffer its array does not have.
    # The first loop looks at both sides whatever is selected and has neither branches nor an early
    # exit, so that it is vectorised and costs little; only a hit is looked at bit by bit.
    @[AlwaysInline]
    private def stray_views?(truthy : StringView*, falsy : StringView*, count : Int32, selected : UInt64, truthy_buffers : Int32, falsy_buffers : Int32) : Bool
      any = 0
      count.times do |bit|
        any |= stray_view(truthy[bit], truthy_buffers) | stray_view(falsy[bit], falsy_buffers)
      end
      return false unless any < 0
      (0...count).any? do |bit|
        (selected.bit(bit) == 1 ? stray_view(truthy[bit], truthy_buffers) : stray_view(falsy[bit], falsy_buffers)) < 0
      end
    end

    # Negative when *view* is an outline one whose buffer index is not in `0...buffers`.
    @[AlwaysInline]
    private def stray_view(view : StringView, buffers : Int32) : Int32
      index = view.buffer_index
      (StringView::INLINE_MAX_LEN &- view.length) & (index | (buffers &- 1 &- index))
    end

    private def zip_views(
      mask : BooleanArray,
      truthy : Utf8ViewArray | BinaryViewArray,
      falsy : Utf8ViewArray | BinaryViewArray,
      pool : MemoryPool,
    ) : {AlignedBuffer, Array(AlignedBuffer), ValidityBitmap?}
      len = mask.length
      if len == 0
        return {AlignedBuffer.allocate(0_i64, pool: pool, zero: false), [] of AlignedBuffer, nil}
      end

      out_views = AlignedBuffer.allocate(len.to_i64 * sizeof(StringView).to_i64, pool: pool, zero: false)
      out_ptr = out_views.as_ptr(StringView)
      t_ptr = truthy.views_ptr
      f_ptr = falsy.views_ptr
      t_bufs = truthy.data_buffers
      f_bufs = falsy.data_buffers
      f_buf_shift = t_bufs.size
      total_nbufs = f_buf_shift + f_bufs.size

      mv_bm = mask.values
      mv_ptr = mv_bm.buffer.data_ptr
      mv_len = mv_bm.buffer.byte_length
      mv_off = mv_bm.bit_offset.to_i64
      mn_bm = mask.validity
      mn_ptr = mn_bm.try(&.buffer.data_ptr)
      mn_len = mn_bm ? mn_bm.buffer.byte_length : 0_i64
      mn_off = mn_bm ? mn_bm.bit_offset.to_i64 : 0_i64

      t_valid = truthy.validity
      f_valid = falsy.validity
      full_words = len >> 6
      rem = len & 63

      out_valid : ValidityBitmap? = nil
      data_bufs : Array(AlignedBuffer)? = nil

      begin
        used = total_nbufs > 0 ? Array(Bool).new(total_nbufs + 1, false) : nil
        used_ptr = used ? used.to_unsafe : Pointer(Bool).null
        live_outline_bytes = 0_i64
        t_count = t_bufs.size.to_u32
        f_count = f_bufs.size.to_u32
        bad = false

        if (t_valid.nil? || truthy.null_count == 0) && (f_valid.nil? || falsy.null_count == 0)
          # Zero-null fast path: word-wise mask + branchless view selection & buffer tracking
          full_words.times do |w|
            base = w << 6
            sel_w = mask_select_word(mv_ptr, mv_len, mv_off, mn_ptr, mn_len, mn_off, base.to_i64)
            if total_nbufs == 0
              t128 = truthy.views.as_ptr(UInt128)
              f128 = falsy.views.as_ptr(UInt128)
              out128 = out_views.as_ptr(UInt128)
              64.times do |bit|
                idx = base + bit
                out128[idx] = ((sel_w >> bit) & 1_u64) != 0_u64 ? t128[idx] : f128[idx]
              end
            else
              bad = stray_views?(t_ptr + base, f_ptr + base, 64, sel_w, t_bufs.size, f_bufs.size)
              break if bad
              64.times do |bit|
                idx = base + bit
                take_t = ((sel_w >> bit) & 1_u64) != 0_u64
                tv = t_ptr[idx]
                fv = f_ptr[idx]
                f_out = fv.length > StringView::INLINE_MAX_LEN
                fv_adj = StringView.new(fv.length, fv.prefix, fv.word_a &+ (f_out ? f_buf_shift : 0), fv.word_b)
                v = take_t ? tv : fv_adj
                out_ptr[idx] = v
                is_out = v.length > StringView::INLINE_MAX_LEN
                live_outline_bytes += is_out ? v.length.to_i64 : 0_i64
                used_ptr[is_out ? v.buffer_index : total_nbufs] = true
              end
            end
          end
          if rem > 0
            base = full_words << 6
            sel_w = mask_select_word(mv_ptr, mv_len, mv_off, mn_ptr, mn_len, mn_off, base.to_i64)
            bad ||= stray_views?(t_ptr + base, f_ptr + base, rem, sel_w, t_bufs.size, f_bufs.size)
            (bad ? 0 : rem).times do |bit|
              idx = base + bit
              take_t = ((sel_w >> bit) & 1_u64) != 0_u64
              tv = t_ptr[idx]
              fv = f_ptr[idx]
              f_out = fv.length > StringView::INLINE_MAX_LEN
              fv_adj = StringView.new(fv.length, fv.prefix, fv.word_a &+ (f_out ? f_buf_shift : 0), fv.word_b)
              v = take_t ? tv : fv_adj
              out_ptr[idx] = v
              if total_nbufs > 0
                is_out = v.length > StringView::INLINE_MAX_LEN
                live_outline_bytes += is_out ? v.length.to_i64 : 0_i64
                used_ptr[is_out ? v.buffer_index : total_nbufs] = true
              end
            end
          end
        else
          # Nullable word-wise path
          words = ValidityBitmap.words_for_bits(len)
          valid_buf = AlignedBuffer.allocate(words.to_i64 * 8_i64, pool: pool, zero: true)
          begin
            valid_words = valid_buf.as_ptr(UInt64)
            tn_ptr = t_valid.try(&.buffer.data_ptr)
            tn_len = t_valid ? t_valid.buffer.byte_length : 0_i64
            tn_off = t_valid ? t_valid.bit_offset.to_i64 : 0_i64
            fn_ptr = f_valid.try(&.buffer.data_ptr)
            fn_len = f_valid ? f_valid.buffer.byte_length : 0_i64
            fn_off = f_valid ? f_valid.bit_offset.to_i64 : 0_i64
            all_valid_acc = UInt64::MAX

            full_words.times do |w|
              base = w << 6
              bit_off = base.to_i64
              sel_w = mask_select_word(mv_ptr, mv_len, mv_off, mn_ptr, mn_len, mn_off, bit_off)
              tn_w = tn_ptr ? ValidityBitmap.read_word_at(tn_ptr, tn_len, tn_off + bit_off) : UInt64::MAX
              fn_w = fn_ptr ? ValidityBitmap.read_word_at(fn_ptr, fn_len, fn_off + bit_off) : UInt64::MAX
              ov = (sel_w & tn_w) | (~sel_w & fn_w)
              valid_words[w] = ov
              all_valid_acc &= ov

              64.times do |bit|
                idx = base + bit
                if ((ov >> bit) & 1_u64) != 0_u64
                  if ((sel_w >> bit) & 1_u64) != 0_u64
                    v = t_ptr[idx]
                    out_ptr[idx] = v
                    if v.length > StringView::INLINE_MAX_LEN
                      next bad = true if v.buffer_index.to_u32! >= t_count
                      used_ptr[v.buffer_index] = true
                      live_outline_bytes += v.length.to_i64
                    end
                  else
                    v = f_ptr[idx]
                    if v.length > StringView::INLINE_MAX_LEN
                      next bad = true if v.buffer_index.to_u32! >= f_count
                      bi = v.buffer_index + f_buf_shift
                      out_ptr[idx] = StringView.new(v.length, v.prefix, bi, v.buffer_offset)
                      used_ptr[bi] = true
                      live_outline_bytes += v.length.to_i64
                    else
                      out_ptr[idx] = v
                    end
                  end
                else
                  out_ptr[idx] = StringView.new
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
              all_valid_acc &= (ov | ~tail_mask)

              rem.times do |bit|
                idx = base + bit
                if ((ov >> bit) & 1_u64) != 0_u64
                  if ((sel_w >> bit) & 1_u64) != 0_u64
                    v = t_ptr[idx]
                    out_ptr[idx] = v
                    if v.length > StringView::INLINE_MAX_LEN
                      next bad = true if v.buffer_index.to_u32! >= t_count
                      used_ptr[v.buffer_index] = true
                      live_outline_bytes += v.length.to_i64
                    end
                  else
                    v = f_ptr[idx]
                    if v.length > StringView::INLINE_MAX_LEN
                      next bad = true if v.buffer_index.to_u32! >= f_count
                      bi = v.buffer_index + f_buf_shift
                      out_ptr[idx] = StringView.new(v.length, v.prefix, bi, v.buffer_offset)
                      used_ptr[bi] = true
                      live_outline_bytes += v.length.to_i64
                    else
                      out_ptr[idx] = v
                    end
                  end
                else
                  out_ptr[idx] = StringView.new
                end
              end
            end

            if all_valid_acc == UInt64::MAX
              valid_buf.release
            else
              out_valid = ValidityBitmap.new(valid_buf, 0, len)
            end
          rescue ex
            valid_buf.release if out_valid.nil?
            raise ex
          end
        end

        raise IndexOutOfBoundsError.new("StringView buffer_index out of bounds for #{t_count} and #{f_count} data buffers") if bad

        data_bufs = if u = used
                      combined_src = Array(AlignedBuffer).new(total_nbufs)
                      t_bufs.each { |b| combined_src << b }
                      f_bufs.each { |b| combined_src << b }
                      finalize_view_data_buffers_with_used(out_views, out_valid, len, combined_src, u, live_outline_bytes, pool)
                    else
                      [] of AlignedBuffer
                    end
        {out_views, data_bufs, out_valid}
      rescue ex
        data_bufs.try(&.each(&.release))
        out_valid.try(&.release)
        out_views.release
        raise ex
      end
    ensure
      Arrow.keep_alive(mask, out_views, truthy, falsy)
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
    ensure
      Arrow.keep_alive(truthy, falsy)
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
    ensure
      Arrow.keep_alive(truthy, falsy)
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
      merged_vals, translations = unify_dictionaries([truthy, falsy], pool)
      sides = [] of Int32Array
      keys_arr : Int32Array? = nil
      begin
        {truthy, falsy}.each_with_index do |dict, side|
          keys_buf = AlignedBuffer.allocate(len.to_i64 * sizeof(Int32).to_i64, pool: pool, zero: false)
          sides << Int32Array.new(keys_buf, len, nil)
          copy_dictionary_keys(dict, translations[side], keys_buf.as_ptr(Int32))
          if validity = dict.validity
            sides[side] = Int32Array.new(keys_buf, len, validity.retain)
          end
        end
        keys_arr = zip_primitive(mask, sides[0], sides[1], pool)
        DictionaryArray.new(keys_arr, merged_vals, nil, truthy.data_type)
      rescue ex
        keys_arr.try(&.release)
        merged_vals.release
        raise ex
      ensure
        sides.each(&.release)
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

    # Filters a single array by a boolean mask directly without allocating an
    # intermediate `SelectionVector` for primitive and string/binary view arrays.
    def filter(
      array : ColumnArray,
      mask : BooleanArray,
      pool : MemoryPool = MemoryPool.default,
    ) : ColumnArray
      raise ArgumentError.new("Filter mask length #{mask.length} != array length #{array.length}") unless array.length == mask.length
      array.ensure_readable
      mask.ensure_readable

      case array
      when Int8Array       then filter_primitive(array, mask, pool)
      when Int16Array      then filter_primitive(array, mask, pool)
      when Int32Array      then filter_primitive(array, mask, pool)
      when Int64Array      then filter_primitive(array, mask, pool)
      when UInt8Array      then filter_primitive(array, mask, pool)
      when UInt16Array     then filter_primitive(array, mask, pool)
      when UInt32Array     then filter_primitive(array, mask, pool)
      when UInt64Array     then filter_primitive(array, mask, pool)
      when Float16Array    then filter_primitive(array, mask, pool)
      when Int256Array     then filter_primitive(array, mask, pool)
      when Float32Array    then filter_primitive(array, mask, pool)
      when Float64Array    then filter_primitive(array, mask, pool)
      when Utf8ViewArray   then filter_utf8_view(array, mask, pool)
      when BinaryViewArray then filter_binary_view(array, mask, pool)
      when ListArray, MapArray, UnionArray, RunEndEncodedArray
        RowRanges.of(mask, pool) { |ranges| copy_ranges([array] of ColumnArray, ranges, pool) }
      else
        sel = SelectionVector.from_boolean_array(mask, pool)
        begin
          take(array, sel, pool)
        ensure
          sel.release
        end
      end
    end

    private def count_filter_mask(mask : BooleanArray) : Int32
      len = mask.length
      return 0 if len == 0
      mn = mask.validity
      return mask.values.valid_count if mn.nil? || mask.null_count == 0

      full_words = len >> 6
      rem = len & 63
      mv_bm = mask.values
      mv_buf = mv_bm.buffer
      mn_buf = mn.buffer
      total = 0

      if mv_bm.bit_offset == 0 && mn.bit_offset == 0 &&
         mv_buf.byte_length >= full_words.to_i64 * 8_i64 &&
         mn_buf.byte_length >= full_words.to_i64 * 8_i64 &&
         (mv_buf.data_ptr.address & 7_u64) == 0_u64 &&
         (mn_buf.data_ptr.address & 7_u64) == 0_u64
        mv_w = mv_buf.as_ptr(UInt64)
        mn_w = mn_buf.as_ptr(UInt64)
        full_words.times { |w| total += (mv_w[w] & mn_w[w]).popcount.to_i32 }
        if rem > 0
          bit_pos = full_words.to_i64 << 6
          w = ValidityBitmap.read_word_at(mv_buf.data_ptr, mv_buf.byte_length, bit_pos) &
              ValidityBitmap.read_word_at(mn_buf.data_ptr, mn_buf.byte_length, bit_pos) &
              ((1_u64 << rem) - 1_u64)
          total += w.popcount.to_i32
        end
      else
        mv_ptr = mv_buf.data_ptr
        mv_len = mv_buf.byte_length
        mv_off = mv_bm.bit_offset.to_i64
        mn_ptr = mn_buf.data_ptr
        mn_len = mn_buf.byte_length
        mn_off = mn.bit_offset.to_i64
        full_words.times do |w|
          bit_off = w.to_i64 << 6
          total += (ValidityBitmap.read_word_at(mv_ptr, mv_len, mv_off + bit_off) &
                    ValidityBitmap.read_word_at(mn_ptr, mn_len, mn_off + bit_off)).popcount.to_i32
        end
        if rem > 0
          bit_off = full_words.to_i64 << 6
          w = ValidityBitmap.read_word_at(mv_ptr, mv_len, mv_off + bit_off) &
              ValidityBitmap.read_word_at(mn_ptr, mn_len, mn_off + bit_off) &
              ((1_u64 << rem) - 1_u64)
          total += w.popcount.to_i32
        end
      end
      total
    ensure
      Arrow.keep_alive(mask)
    end

    @[AlwaysInline]
    private def filter_word_branchless(
      out_ptr : Pointer(T),
      src_ptr : Pointer(T),
      base : Int32,
      out_i : Int32,
      word : UInt64,
    ) : Int32 forall T
      # Split 64-bit word into four 16-bit chunks with precomputed output offsets
      # so Apple Silicon's OOO engine executes all 4 store streams in parallel.
      w0 = word & 0xFFFF_u64
      w1 = (word >> 16) & 0xFFFF_u64
      w2 = (word >> 32) & 0xFFFF_u64
      w3 = word >> 48
      c0 = w0.popcount.to_i32
      c1 = w1.popcount.to_i32
      c2 = w2.popcount.to_i32
      c3 = w3.popcount.to_i32

      p0 = out_ptr + out_i
      p1 = p0 + c0
      p2 = p1 + c1
      p3 = p2 + c2
      s0 = src_ptr + base
      s1 = s0 + 16
      s2 = s0 + 32
      s3 = s0 + 48

      i0 = 0
      16.times do |k|
        p0[i0] = s0[k]
        i0 += ((w0 >> k) & 1_u64).to_i32
      end
      i1 = 0
      16.times do |k|
        p1[i1] = s1[k]
        i1 += ((w1 >> k) & 1_u64).to_i32
      end
      i2 = 0
      16.times do |k|
        p2[i2] = s2[k]
        i2 += ((w2 >> k) & 1_u64).to_i32
      end
      i3 = 0
      16.times do |k|
        p3[i3] = s3[k]
        i3 += ((w3 >> k) & 1_u64).to_i32
      end

      out_i + c0 + c1 + c2 + c3
    end

    private def filter_primitive(
      array : PrimitiveArray(T),
      mask : BooleanArray,
      pool : MemoryPool,
    ) : PrimitiveArray(T) forall T
      len = array.length
      out_len = count_filter_mask(mask)
      if out_len == 0
        return PrimitiveArray(T).new(AlignedBuffer.allocate(0_i64, pool: pool, zero: false), 0, nil, array.data_type)
      end
      return array.retain if out_len == len

      out_buf = AlignedBuffer.allocate(out_len.to_i64 * sizeof(T).to_i64, pool: pool, zero: false)
      out_ptr = out_buf.as_ptr(T)
      src_ptr = array.values_ptr
      full_words = len >> 6
      rem = len & 63

      mv_bm = mask.values
      mv_buf = mv_bm.buffer
      mn_bm = mask.validity
      mn_buf = mn_bm.try(&.buffer)
      aligned_mask = mv_bm.bit_offset == 0 && (mn_bm.nil? || mn_bm.bit_offset == 0) &&
                     mv_buf.byte_length >= full_words.to_i64 * 8_i64 &&
                     (mn_buf.nil? || mn_buf.byte_length >= full_words.to_i64 * 8_i64) &&
                     (mv_buf.data_ptr.address & 7_u64) == 0_u64 &&
                     (mn_buf.nil? || (mn_buf.data_ptr.address & 7_u64) == 0_u64)

      if (src_valid = array.validity).nil? || array.null_count == 0
        begin
          out_i = 0
          use_branchless = out_len.to_i64 * 4_i64 >= len.to_i64
          safe_branchless_limit = out_len - 64

          if aligned_mask
            mv_w = mv_buf.as_ptr(UInt64)
            mn_w = mn_buf.try(&.as_ptr(UInt64))
            if use_branchless
              full_words.times do |w|
                word = mn_w ? (mv_w[w] & mn_w[w]) : mv_w[w]
                next if word == 0_u64
                base = w << 6
                if word == UInt64::MAX
                  AlignedLibC.memcpy((out_ptr + out_i).as(Void*), (src_ptr + base).as(Void*), (64_i64 * sizeof(T).to_i64).to_u64)
                  out_i += 64
                elsif out_i < safe_branchless_limit
                  out_i = filter_word_branchless(out_ptr, src_ptr, base, out_i, word)
                else
                  while word != 0_u64
                    tz = word.trailing_zeros_count
                    out_ptr[out_i] = src_ptr[base + tz]
                    out_i += 1
                    word &= word - 1_u64
                  end
                end
              end
            else
              full_words.times do |w|
                word = mn_w ? (mv_w[w] & mn_w[w]) : mv_w[w]
                next if word == 0_u64
                base = w << 6
                if word == UInt64::MAX
                  AlignedLibC.memcpy((out_ptr + out_i).as(Void*), (src_ptr + base).as(Void*), (64_i64 * sizeof(T).to_i64).to_u64)
                  out_i += 64
                else
                  while word != 0_u64
                    tz = word.trailing_zeros_count
                    out_ptr[out_i] = src_ptr[base + tz]
                    out_i += 1
                    word &= word - 1_u64
                  end
                end
              end
            end
            if rem > 0
              base = full_words << 6
              word = mask_select_word(mv_buf.data_ptr, mv_buf.byte_length, 0_i64, mn_buf.try(&.data_ptr), mn_buf ? mn_buf.byte_length : 0_i64, 0_i64, base.to_i64) &
                     ((1_u64 << rem) - 1_u64)
              while word != 0_u64
                tz = word.trailing_zeros_count
                out_ptr[out_i] = src_ptr[base + tz]
                out_i += 1
                word &= word - 1_u64
              end
            end
          else
            mv_ptr = mv_buf.data_ptr
            mv_len = mv_buf.byte_length
            mv_off = mv_bm.bit_offset.to_i64
            mn_ptr = mn_buf.try(&.data_ptr)
            mn_len = mn_buf ? mn_buf.byte_length : 0_i64
            mn_off = mn_bm ? mn_bm.bit_offset.to_i64 : 0_i64
            full_words.times do |w|
              base = w << 6
              word = mask_select_word(mv_ptr, mv_len, mv_off, mn_ptr, mn_len, mn_off, base.to_i64)
              next if word == 0_u64
              if word == UInt64::MAX
                AlignedLibC.memcpy((out_ptr + out_i).as(Void*), (src_ptr + base).as(Void*), (64_i64 * sizeof(T).to_i64).to_u64)
                out_i += 64
              elsif use_branchless && out_i < safe_branchless_limit
                out_i = filter_word_branchless(out_ptr, src_ptr, base, out_i, word)
              else
                while word != 0_u64
                  tz = word.trailing_zeros_count
                  out_ptr[out_i] = src_ptr[base + tz]
                  out_i += 1
                  word &= word - 1_u64
                end
              end
            end
            if rem > 0
              base = full_words << 6
              word = mask_select_word(mv_ptr, mv_len, mv_off, mn_ptr, mn_len, mn_off, base.to_i64) &
                     ((1_u64 << rem) - 1_u64)
              while word != 0_u64
                tz = word.trailing_zeros_count
                out_ptr[out_i] = src_ptr[base + tz]
                out_i += 1
                word &= word - 1_u64
              end
            end
          end

          return PrimitiveArray(T).new(out_buf, out_len, nil, array.data_type)
        rescue ex
          out_buf.release
          raise ex
        end
      end

      # Nullable source primitive array: direct word-wise value + validity filtering
      out_words_count = ValidityBitmap.words_for_bits(out_len)
      valid_buf : AlignedBuffer? = nil
      out_valid : ValidityBitmap? = nil
      begin
        valid_buf = AlignedBuffer.allocate(out_words_count.to_i64 * 8_i64, pool: pool, zero: true)
        valid_words = valid_buf.as_ptr(UInt64)
        sv_buf = src_valid.buffer
        sv_ptr = sv_buf.data_ptr
        sv_len = sv_buf.byte_length
        sv_off = src_valid.bit_offset.to_i64
        aligned_sv = sv_off == 0_i64 && sv_len >= full_words.to_i64 * 8_i64 && (sv_ptr.address & 7_u64) == 0_u64
        sv_words = aligned_sv ? sv_buf.as_ptr(UInt64) : Pointer(UInt64).null

        mv_ptr = mv_buf.data_ptr
        mv_len = mv_buf.byte_length
        mv_off = mv_bm.bit_offset.to_i64
        mn_ptr = mn_buf.try(&.data_ptr)
        mn_len = mn_buf ? mn_buf.byte_length : 0_i64
        mn_off = mn_bm ? mn_bm.bit_offset.to_i64 : 0_i64
        mv_w = aligned_mask ? mv_buf.as_ptr(UInt64) : Pointer(UInt64).null
        mn_w = (aligned_mask && mn_buf) ? mn_buf.as_ptr(UInt64) : Pointer(UInt64).null

        out_i = 0
        ov_word = 0_u64
        ov_bit = 0
        ov_idx = 0
        all_valid_acc = UInt64::MAX

        full_words.times do |w|
          word = if aligned_mask
                   mn_w.null? ? mv_w[w] : (mv_w[w] & mn_w[w])
                 else
                   mask_select_word(mv_ptr, mv_len, mv_off, mn_ptr, mn_len, mn_off, w.to_i64 << 6)
                 end
          next if word == 0_u64
          base = w << 6
          sv_w = aligned_sv ? sv_words[w] : ValidityBitmap.read_word_at(sv_ptr, sv_len, sv_off + base.to_i64)

          while word != 0_u64
            tz = word.trailing_zeros_count
            out_ptr[out_i] = src_ptr[base + tz]
            ov_word |= (((sv_w >> tz) & 1_u64) << ov_bit)
            out_i += 1
            ov_bit += 1
            if ov_bit == 64
              valid_words[ov_idx] = ov_word
              all_valid_acc &= ov_word
              ov_idx += 1
              ov_word = 0_u64
              ov_bit = 0
            end
            word &= word - 1_u64
          end
        end

        if rem > 0
          base = full_words << 6
          word = mask_select_word(mv_ptr, mv_len, mv_off, mn_ptr, mn_len, mn_off, base.to_i64) &
                 ((1_u64 << rem) - 1_u64)
          if word != 0_u64
            sv_w = ValidityBitmap.read_word_at(sv_ptr, sv_len, sv_off + base.to_i64)
            while word != 0_u64
              tz = word.trailing_zeros_count
              out_ptr[out_i] = src_ptr[base + tz]
              ov_word |= (((sv_w >> tz) & 1_u64) << ov_bit)
              out_i += 1
              ov_bit += 1
              if ov_bit == 64
                valid_words[ov_idx] = ov_word
                all_valid_acc &= ov_word
                ov_idx += 1
                ov_word = 0_u64
                ov_bit = 0
              end
              word &= word - 1_u64
            end
          end
        end

        if ov_bit > 0
          valid_words[ov_idx] = ov_word
          tail_mask = (1_u64 << ov_bit) - 1_u64
          all_valid_acc &= (ov_word | ~tail_mask)
        end

        if all_valid_acc == UInt64::MAX
          valid_buf.release
          valid_buf = nil
        else
          vb_buf = valid_buf
          valid_buf = nil
          out_valid = ValidityBitmap.new(vb_buf, 0, out_len)
        end
        PrimitiveArray(T).new(out_buf, out_len, out_valid, array.data_type)
      rescue ex
        out_valid.try(&.release)
        valid_buf.try(&.release)
        out_buf.release
        raise ex
      end
    ensure
      Arrow.keep_alive(mask, array)
    end

    private def filter_utf8_view(
      array : Utf8ViewArray,
      mask : BooleanArray,
      pool : MemoryPool,
    ) : Utf8ViewArray
      out_views, out_valid, data_bufs, out_len = filter_views_core(array, mask, pool)
      begin
        Utf8ViewArray.new(out_views, data_bufs, out_len, out_valid)
      rescue ex
        data_bufs.each(&.release)
        out_valid.try(&.release)
        out_views.release
        raise ex
      end
    end

    private def filter_binary_view(
      array : BinaryViewArray,
      mask : BooleanArray,
      pool : MemoryPool,
    ) : BinaryViewArray
      out_views, out_valid, data_bufs, out_len = filter_views_core(array, mask, pool)
      begin
        BinaryViewArray.new(out_views, data_bufs, out_len, out_valid)
      rescue ex
        data_bufs.each(&.release)
        out_valid.try(&.release)
        out_views.release
        raise ex
      end
    end

    private def filter_views_core(
      array : Utf8ViewArray | BinaryViewArray,
      mask : BooleanArray,
      pool : MemoryPool,
    ) : {AlignedBuffer, ValidityBitmap?, Array(AlignedBuffer), Int32}
      len = array.length
      out_len = count_filter_mask(mask)
      if out_len == 0
        return {AlignedBuffer.allocate(0_i64, pool: pool, zero: false), nil, [] of AlignedBuffer, 0}
      end

      src_bufs = array.data_buffers
      nbufs = src_bufs.size
      out_views = AlignedBuffer.allocate(out_len.to_i64 * sizeof(StringView).to_i64, pool: pool, zero: false)
      out_ptr = out_views.as_ptr(StringView)
      out128 = out_views.as_ptr(UInt128)
      src_ptr = array.views_ptr
      src128 = array.views.as_ptr(UInt128)
      full_words = len >> 6
      rem = len & 63

      mv_bm = mask.values
      mv_buf = mv_bm.buffer
      mn_bm = mask.validity
      mn_buf = mn_bm.try(&.buffer)
      aligned_mask = mv_bm.bit_offset == 0 && (mn_bm.nil? || mn_bm.bit_offset == 0) &&
                     mv_buf.byte_length >= full_words.to_i64 * 8_i64 &&
                     (mn_buf.nil? || mn_buf.byte_length >= full_words.to_i64 * 8_i64) &&
                     (mv_buf.data_ptr.address & 7_u64) == 0_u64 &&
                     (mn_buf.nil? || (mn_buf.data_ptr.address & 7_u64) == 0_u64)
      mv_ptr = mv_buf.data_ptr
      mv_len = mv_buf.byte_length
      mv_off = mv_bm.bit_offset.to_i64
      mn_ptr = mn_buf.try(&.data_ptr)
      mn_len = mn_buf ? mn_buf.byte_length : 0_i64
      mn_off = mn_bm ? mn_bm.bit_offset.to_i64 : 0_i64
      mv_w = aligned_mask ? mv_buf.as_ptr(UInt64) : Pointer(UInt64).null
      mn_w = (aligned_mask && mn_buf) ? mn_buf.as_ptr(UInt64) : Pointer(UInt64).null

      out_valid : ValidityBitmap? = nil
      data_bufs : Array(AlignedBuffer)? = nil

      begin
        if (src_valid = array.validity).nil? || array.null_count == 0
          out_i = 0
          use_branchless = out_len.to_i64 * 4_i64 >= len.to_i64
          safe_branchless_limit = out_len - 64

          # Pass 1: Pure 128-bit view filtering (4-way branchless when dense, CTZ when sparse)
          full_words.times do |w|
            word = if aligned_mask
                     mn_w.null? ? mv_w[w] : (mv_w[w] & mn_w[w])
                   else
                     mask_select_word(mv_ptr, mv_len, mv_off, mn_ptr, mn_len, mn_off, w.to_i64 << 6)
                   end
            next if word == 0_u64
            base = w << 6
            if word == UInt64::MAX
              AlignedLibC.memcpy((out128 + out_i).as(Void*), (src128 + base).as(Void*), (64_i64 * sizeof(UInt128).to_i64).to_u64)
              out_i += 64
            elsif use_branchless && out_i < safe_branchless_limit
              out_i = filter_word_branchless(out128, src128, base, out_i, word)
            else
              while word != 0_u64
                tz = word.trailing_zeros_count
                out128[out_i] = src128[base + tz]
                out_i += 1
                word &= word - 1_u64
              end
            end
          end
          if rem > 0
            base = full_words << 6
            word = mask_select_word(mv_ptr, mv_len, mv_off, mn_ptr, mn_len, mn_off, base.to_i64) & ((1_u64 << rem) - 1_u64)
            while word != 0_u64
              tz = word.trailing_zeros_count
              out128[out_i] = src128[base + tz]
              out_i += 1
              word &= word - 1_u64
            end
          end

          return {out_views, nil, [] of AlignedBuffer, out_len} if nbufs == 0

          # Branchless scan of surviving views for live outline bytes & buffer usage
          nbufs_u32 = nbufs.to_u32
          live_outline_bytes = 0_i64
          bad_bi = 0_u32
          if nbufs <= 64
            used_mask = 0_u64
            i = 0
            while i < out_len
              v = out_ptr[i]
              is_out = v.length > StringView::INLINE_MAX_LEN
              bi = is_out ? v.buffer_index.to_u32! : 0_u32
              bad_bi |= (bi >= nbufs_u32) ? 1_u32 : 0_u32
              used_mask |= (is_out ? 1_u64 : 0_u64) << (bi & 63_u32)
              live_outline_bytes += is_out ? v.length.to_i64 : 0_i64
              i += 1
            end
            if bad_bi != 0_u32
              out_len.times do |j|
                v = out_ptr[j]
                if v.length > StringView::INLINE_MAX_LEN && v.buffer_index.to_u32! >= nbufs_u32
                  raise IndexOutOfBoundsError.new("StringView buffer_index #{v.buffer_index} out of bounds for #{nbufs} data buffers")
                end
              end
            end
            data_bufs = finalize_view_data_buffers_with_mask(out_views, nil, out_len, src_bufs, used_mask, live_outline_bytes, pool)
            return {out_views, nil, data_bufs, out_len}
          else
            used = Array(Bool).new(nbufs + 1, false)
            used_ptr = used.to_unsafe
            i = 0
            while i < out_len
              v = out_ptr[i]
              is_out = v.length > StringView::INLINE_MAX_LEN
              bi = is_out ? v.buffer_index.to_u32! : 0_u32
              in_range = bi < nbufs_u32
              bad_bi |= in_range ? 0_u32 : 1_u32
              used_ptr[(is_out && in_range) ? bi : nbufs_u32] = true
              live_outline_bytes += is_out ? v.length.to_i64 : 0_i64
              i += 1
            end
            if bad_bi != 0_u32
              out_len.times do |j|
                v = out_ptr[j]
                if v.length > StringView::INLINE_MAX_LEN && v.buffer_index.to_u32! >= nbufs_u32
                  raise IndexOutOfBoundsError.new("StringView buffer_index #{v.buffer_index} out of bounds for #{nbufs} data buffers")
                end
              end
            end
            data_bufs = finalize_view_data_buffers_with_used(out_views, nil, out_len, src_bufs, used, live_outline_bytes, pool)
            return {out_views, nil, data_bufs, out_len}
          end
        end

        # Nullable views filter
        out_words_count = ValidityBitmap.words_for_bits(out_len)
        valid_buf = AlignedBuffer.allocate(out_words_count.to_i64 * 8_i64, pool: pool, zero: true)
        used = nbufs > 0 ? Array(Bool).new(nbufs, false) : nil
        used_ptr = used ? used.to_unsafe : Pointer(Bool).null
        nbufs_u32 = nbufs.to_u32
        live_outline_bytes = 0_i64
        begin
          valid_words = valid_buf.as_ptr(UInt64)
          sv_buf = src_valid.buffer
          sv_ptr = sv_buf.data_ptr
          sv_len = sv_buf.byte_length
          sv_off = src_valid.bit_offset.to_i64
          out_i = 0
          ov_word = 0_u64
          ov_bit = 0
          ov_idx = 0
          all_valid_acc = UInt64::MAX

          full_words.times do |w|
            word = if aligned_mask
                     mn_w.null? ? mv_w[w] : (mv_w[w] & mn_w[w])
                   else
                     mask_select_word(mv_ptr, mv_len, mv_off, mn_ptr, mn_len, mn_off, w.to_i64 << 6)
                   end
            next if word == 0_u64
            base = w << 6
            sv_w = ValidityBitmap.read_word_at(sv_ptr, sv_len, sv_off + base.to_i64)
            while word != 0_u64
              tz = word.trailing_zeros_count
              if ((sv_w >> tz) & 1_u64) != 0_u64
                v = src_ptr[base + tz]
                out_ptr[out_i] = v
                ov_word |= (1_u64 << ov_bit)
                if v.length > StringView::INLINE_MAX_LEN
                  bi = v.buffer_index
                  if bi.to_u32! >= nbufs_u32
                    raise IndexOutOfBoundsError.new("StringView buffer_index #{bi} out of bounds for #{nbufs} data buffers")
                  end
                  used_ptr[bi] = true
                  live_outline_bytes += v.length.to_i64
                end
              else
                out_ptr[out_i] = StringView.new
              end
              out_i += 1
              ov_bit += 1
              if ov_bit == 64
                valid_words[ov_idx] = ov_word
                all_valid_acc &= ov_word
                ov_idx += 1
                ov_word = 0_u64
                ov_bit = 0
              end
              word &= word - 1_u64
            end
          end

          if rem > 0
            base = full_words << 6
            word = mask_select_word(mv_ptr, mv_len, mv_off, mn_ptr, mn_len, mn_off, base.to_i64) & ((1_u64 << rem) - 1_u64)
            if word != 0_u64
              sv_w = ValidityBitmap.read_word_at(sv_ptr, sv_len, sv_off + base.to_i64)
              while word != 0_u64
                tz = word.trailing_zeros_count
                if ((sv_w >> tz) & 1_u64) != 0_u64
                  v = src_ptr[base + tz]
                  out_ptr[out_i] = v
                  ov_word |= (1_u64 << ov_bit)
                  if v.length > StringView::INLINE_MAX_LEN
                    bi = v.buffer_index
                    if bi.to_u32! >= nbufs_u32
                      raise IndexOutOfBoundsError.new("StringView buffer_index #{bi} out of bounds for #{nbufs} data buffers")
                    end
                    used_ptr[bi] = true
                    live_outline_bytes += v.length.to_i64
                  end
                else
                  out_ptr[out_i] = StringView.new
                end
                out_i += 1
                ov_bit += 1
                if ov_bit == 64
                  valid_words[ov_idx] = ov_word
                  all_valid_acc &= ov_word
                  ov_idx += 1
                  ov_word = 0_u64
                  ov_bit = 0
                end
                word &= word - 1_u64
              end
            end
          end

          if ov_bit > 0
            valid_words[ov_idx] = ov_word
            tail_mask = (1_u64 << ov_bit) - 1_u64
            all_valid_acc &= (ov_word | ~tail_mask)
          end

          if all_valid_acc == UInt64::MAX
            valid_buf.release
          else
            out_valid = ValidityBitmap.new(valid_buf, 0, out_len)
          end
        rescue ex
          valid_buf.release if out_valid.nil?
          raise ex
        end

        data_bufs = if u = used
                      finalize_view_data_buffers_with_used(out_views, out_valid, out_len, src_bufs, u, live_outline_bytes, pool)
                    else
                      [] of AlignedBuffer
                    end
        {out_views, out_valid, data_bufs, out_len}
      rescue ex
        data_bufs.try(&.each(&.release))
        out_valid.try(&.release)
        out_views.release
        raise ex
      end
    ensure
      Arrow.keep_alive(mask, array, out_views)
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
