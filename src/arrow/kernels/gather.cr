require "arrow-array"
require "./dictionary_unifier"

module Arrow
  # A stretch of consecutive rows of one of several arrays, or of null rows.
  # :nodoc:
  struct RowRange
    NULLS = -1

    # Index of the array, or `NULLS`.
    getter source : Int32
    getter start : Int32
    getter length : Int32

    def initialize(@source : Int32, @start : Int32, @length : Int32)
    end
  end

  # The rows of a result as stretches of its sources. Kept off the GC heap, since a random
  # selection has one stretch per row.
  # :nodoc:
  class RowRanges
    include Enumerable(RowRange)

    # Rows of all ranges together.
    getter total : Int32 = 0

    @list : TypedBufferBuilder(RowRange)

    def initialize(pool : MemoryPool, capacity : Int32 = 64)
      @list = TypedBufferBuilder(RowRange).new(capacity, pool)
    end

    def size : Int32
      @list.size
    end

    # Yields new ranges, and releases them afterwards.
    def self.collect(pool : MemoryPool, capacity : Int32 = 64, &)
      ranges = new(pool, capacity)
      begin
        yield ranges
      ensure
        ranges.release
      end
    end

    # The rows *sel* picks from a single source.
    def self.of(sel : SelectionVector, pool : MemoryPool, &)
      collect(pool, Math.min(sel.length, 1 << 20)) do |ranges|
        indices = sel.indices_ptr
        i = 0
        while i < sel.length
          ranges.add(0, indices[i].to_i32!, 1)
          i &+= 1
        end
        yield ranges
      end
    ensure
      Arrow.keep_alive(sel)
    end

    # The rows of a single source where *mask* is true.
    def self.of(mask : BooleanArray, pool : MemoryPool, &)
      collect(pool, Math.min(mask.length // 4 + 1, 1 << 20)) do |ranges|
        values = mask.values
        validity = mask.validity
        row = 0
        while row < mask.length
          count = Math.min(mask.length - row, 64)
          word = word_at(values, row)
          word &= word_at(validity, row) if validity
          word &= (1_u64 << count) - 1 if count < 64
          while word != 0
            skipped = word.trailing_zeros_count.to_i32
            length = (~(word >> skipped)).trailing_zeros_count.to_i32
            ranges.add(0, row + skipped, length)
            break if skipped + length >= 64
            word &= UInt64::MAX << (skipped + length)
          end
          row += count
        end
        yield ranges
      end
    ensure
      Arrow.keep_alive(mask)
    end

    @[AlwaysInline]
    private def self.word_at(bitmap : ValidityBitmap, row : Int32) : UInt64
      ValidityBitmap.read_word_at(bitmap.buffer.data_ptr, bitmap.buffer.byte_length, bitmap.bit_offset.to_i64 + row)
    end

    # The rows *indices* pick from a single source; negative ones give null rows.
    def self.of(indices : Array(Int32), pool : MemoryPool, &)
      collect(pool, Math.min(indices.size, 1 << 20)) do |ranges|
        indices.each { |index| index < 0 ? ranges.add_nulls(1) : ranges.add(0, index, 1) }
        yield ranges
      end
    end

    @[AlwaysInline]
    def add(source : Int32, start : Int32, length : Int32) : Nil
      return if length <= 0
      count(length)
      if (index = @list.size &- 1) >= 0
        last = @list.unsafe_fetch(index)
        if last.source == source && last.start.to_i64 &+ last.length == start
          @list.unsafe_put(index, RowRange.new(source, last.start, last.length &+ length))
          return
        end
      end
      @list.append(RowRange.new(source, start, length))
    end

    def add_nulls(length : Int32) : Nil
      return if length <= 0
      count(length)
      index = @list.size &- 1
      if index >= 0 && (last = @list.unsafe_fetch(index)).source == RowRange::NULLS
        @list.unsafe_put(index, RowRange.new(RowRange::NULLS, 0, last.length &+ length))
      else
        @list.append(RowRange.new(RowRange::NULLS, 0, length))
      end
    end

    def each(& : RowRange ->) : Nil
      i = 0
      while i < @list.size
        yield @list.unsafe_fetch(i)
        i &+= 1
      end
    end

    def [](index : Int32) : RowRange
      @list[index]
    end

    def release : Nil
      @list.release
    end

    @[AlwaysInline]
    private def count(length : Int32) : Nil
      total = @total.to_i64 &+ length
      raise OverflowError.new("Result length #{total} exceeds Int32::MAX") if total > Int32::MAX
      @total = total.to_i32!
    end
  end

  # The nulls of a view array, and where its data buffers are among those of all sources.
  # :nodoc:
  struct ViewSource
    NOTHING = StringView.make_inline(Pointer(UInt8).null, 0)

    def initialize(@validity : ValidityBitmap?, @base : Int32, @buffer_count : Int32)
    end

    # Fixes the buffer indices of the views copied to *target* for *range*, marks the
    # buffers in *used* and returns the number of bytes referred to there.
    @[AlwaysInline]
    def adjust(range : RowRange, target : Pointer(StringView), used : Pointer(Bool)) : Int64
      live = 0_i64
      i = 0
      while i < range.length
        view = (target + i).as(Pointer(Int32)) # length, prefix, buffer index, offset
        if view[0] > StringView::INLINE_MAX_LEN
          index = view[2]
          if (validity = @validity) && validity.null?(range.start &+ i)
            target[i] = NOTHING
          elsif 0 <= index < @buffer_count
            used[@base &+ index] = true
            live &+= view[0]
            view[2] = @base &+ index
          else
            raise IndexOutOfBoundsError.new("StringView buffer_index #{index} out of bounds for #{@buffer_count} data buffers")
          end
        end
        i &+= 1
      end
      live
    end
  end

  # Writes a bitmap from stretches of others.
  # :nodoc:
  struct BitGatherer
    # Whether a bit was cleared.
    getter? any_unset = false

    @words : Pointer(UInt64)
    @word = 0_u64
    @bit = 0

    def initialize(buffer : AlignedBuffer)
      @words = buffer.as_ptr(UInt64)
    end

    # Appends the lowest *count* bits of *word*, 1 to 64 of them.
    @[AlwaysInline]
    def append(word : UInt64, count : Int32) : Nil
      mask = UInt64::MAX >> (64 &- count)
      word &= mask
      @any_unset ||= word != mask
      @word |= word << @bit
      filled = @bit &+ count
      if filled >= 64
        @words.value = @word
        @words += 1
        @word = @bit == 0 ? 0_u64 : word >> (64 &- @bit)
        filled &-= 64
      end
      @bit = filled
    end

    def fill(value : Bool, count : Int32) : Nil
      word = value ? UInt64::MAX : 0_u64
      while count > 0
        step = Math.min(count, 64)
        append(word, step)
        count &-= step
      end
    end

    def copy(source : ValidityBitmap, start : Int32, count : Int32) : Nil
      bytes = source.buffer.data_ptr
      size = source.buffer.byte_length
      position = source.bit_offset.to_i64 &+ start
      if count == 1
        return append((bytes[position >> 3] >> (position & 7)).to_u64, 1)
      end
      while count > 0
        step = Math.min(count, 64)
        append(ValidityBitmap.read_word_at(bytes, size, position), step)
        position &+= step
        count &-= step
      end
    ensure
      Arrow.keep_alive(source)
    end

    def finish : Nil
      @words.value = @word if @bit > 0
    end
  end

  module Kernels
    extend self

    # Assembles an array from stretches of *sources*, which must have the type of the first.
    # Nested values are copied stretch by stretch,
    # not element by element.
    private def gather_ranges(arrays : Array(ColumnArray), ranges : RowRanges, pool : MemoryPool) : ColumnArray
      sources = arrays.map(&.as(ColumnArray)) # the argument may be an array of a subclass
      first = sources[0]
      type = first.data_type
      sources.each do |source|
        next if source.data_type == type && source.class == first.class
        raise TypeError.new("Type mismatch: expected #{type}, got #{source.data_type}")
      end
      sources.each(&.ensure_readable)
      lengths = sources.map(&.length)
      ranges.each do |range|
        next if range.source < 0
        length = lengths.unsafe_fetch(range.source)
        next if range.start >= 0 && range.start.to_i64 + range.length <= length
        outside = range.start >= 0 && range.start < length ? length : range.start
        raise IndexOutOfBoundsError.new("Row #{outside} is out of bounds for array length #{length}")
      end
      copy_ranges(sources, ranges, pool)
    end

    private def with_materialized(arrays : Array(ColumnArray), pool : MemoryPool, & : Array(ColumnArray) -> ColumnArray) : ColumnArray
      dense = Array(ColumnArray).new(arrays.size)
      begin
        arrays.each { |array| dense << (array.is_a?(ConstantArray) ? materialize_constant(array, pool) : array.retain) }
        yield dense
      ensure
        dense.each(&.release)
      end
    end

    # `#gather_ranges` for sources and ranges known to fit.
    private def copy_ranges(sources : Array(ColumnArray), ranges : RowRanges, pool : MemoryPool) : ColumnArray
      return with_materialized(sources, pool) { |dense| copy_ranges(dense, ranges, pool) } if sources.any?(ConstantArray)
      first = sources[0]
      if ranges.size == 1 && (range = ranges[0]).source >= 0 && range.length == sources[range.source].length
        return sources[range.source].retain
      end
      case first
      when NullColumnArray then NullColumnArray.new(ranges.total)
      when PrimitiveArray, Decimal128Array, IntervalArray, FixedSizeBinaryArray
        copy_fixed_ranges(sources, ranges, pool)
      when BooleanArray       then copy_boolean_ranges(sources, ranges, pool)
      when Utf8ViewArray      then copy_view_ranges(sources, ranges, Utf8ViewArray, pool)
      when BinaryViewArray    then copy_view_ranges(sources, ranges, BinaryViewArray, pool)
      when StructArray        then copy_struct_ranges(sources, ranges, pool)
      when ListArray          then copy_list_ranges(sources, ranges, ListArray, pool)
      when MapArray           then copy_list_ranges(sources, ranges, MapArray, pool)
      when FixedSizeListArray then copy_fixed_list_ranges(sources, ranges, pool)
      when ListViewArray      then copy_list_view_ranges(sources, ranges, pool)
      when DictionaryArray    then copy_dictionary_ranges(sources, ranges, pool)
      when UnionArray         then copy_union_ranges(sources, ranges, pool)
      when RunEndEncodedArray then copy_run_ranges(sources, ranges, pool)
      else                         raise UnsupportedError.new("Cannot gather from #{first.class}")
      end
    end

    # The address and byte width of values stored one after the other.
    private def fixed_values(array : ColumnArray) : {Pointer(UInt8), Int32}
      case array
      when PrimitiveArray       then {array.values.data_ptr, array.data_type.primitive_byte_width.not_nil!.to_i32}
      when Decimal128Array      then {array.values.data_ptr, 16}
      when IntervalArray        then {array.values.data_ptr, array.byte_width.to_i32}
      when FixedSizeBinaryArray then {array.values_ptr, array.byte_width}
      else                           raise UnsupportedError.new("#{array.data_type} has no fixed width")
      end
    end

    # An array of the type and class of *like*.
    private def fixed_array(like : ColumnArray, values : AlignedBuffer, length : Int32, validity : ValidityBitmap?) : ColumnArray
      type = like.data_type
      {% begin %}
      case like
      {% for name in %w(Int8 Int16 Int32 Int64 UInt8 UInt16 UInt32 UInt64 Float16 Float32 Float64 Int256 Decimal128 Interval FixedSizeBinary) %}
      when {{name.id}}Array then {{name.id}}Array.new(values, length, validity, type)
      {% end %}
      else raise UnsupportedError.new("#{type} has no fixed width")
      end
      {% end %}
    end

    # The validity of the gathered rows, or nil if none is null.
    private def gather_validity(sources : Array(ColumnArray), ranges : RowRanges, pool : MemoryPool) : ValidityBitmap?
      bitmaps = sources.map { |source| source.null_count == 0 ? nil : source.validity }
      return nil if bitmaps.all?(&.nil?) && ranges.none? { |range| range.source < 0 }
      buffer = AlignedBuffer.allocate(ValidityBitmap.words_for_bits(ranges.total).to_i64 * 8, pool: pool)
      bits = BitGatherer.new(buffer)
      ranges.each do |range|
        if range.source < 0
          bits.fill(false, range.length)
        elsif bitmap = bitmaps.unsafe_fetch(range.source)
          bits.copy(bitmap, range.start, range.length)
        else
          bits.fill(true, range.length)
        end
      end
      bits.finish
      return ValidityBitmap.new(buffer, 0, ranges.total) if bits.any_unset?
      buffer.release
      nil
    end

    # The values of *sources*, `width` bytes each; zeros for null ranges.
    private def gather_bytes(sources : Array(Pointer(UInt8)), width : Int32, ranges : RowRanges, pool : MemoryPool) : AlignedBuffer
      buffer = AlignedBuffer.allocate(ranges.total.to_i64 * width, pool: pool)
      return buffer if width == 0
      {% begin %}
      case width
      {% for size in [1, 2, 4, 8, 16, 32] %}
      when {{size}} then gather_blocks(sources, StaticArray(UInt8, {{size}}), ranges, buffer)
      {% end %}
      else
        target = buffer.data_ptr
        ranges.each do |range|
          bytes = range.length.to_i64 &* width
          if range.source < 0
            AlignedLibC.memset(target.as(Void*), 0, bytes.to_u64)
          else
            AlignedLibC.memcpy(target.as(Void*), (sources.unsafe_fetch(range.source) + range.start.to_i64 &* width).as(Void*), bytes.to_u64)
          end
          target += bytes
        end
      end
      {% end %}
      buffer
    end

    private def gather_blocks(sources : Array(Pointer(UInt8)), block : B.class, ranges : RowRanges, buffer : AlignedBuffer) : Nil forall B
      target = buffer.as_ptr(B)
      ranges.each do |range|
        if range.source < 0
          AlignedLibC.memset(target.as(Void*), 0, (range.length.to_i64 &* sizeof(B)).to_u64)
        else
          source = sources.unsafe_fetch(range.source).as(Pointer(B)) + range.start
          if range.length == 1
            target.value = source.value
          else
            AlignedLibC.memcpy(target.as(Void*), source.as(Void*), (range.length.to_i64 &* sizeof(B)).to_u64)
          end
        end
        target += range.length
      end
    ensure
      Arrow.keep_alive(buffer)
    end

    private def copy_fixed_ranges(sources : Array(ColumnArray), ranges : RowRanges, pool : MemoryPool) : ColumnArray
      width = fixed_values(sources[0])[1]
      Handles.collect do |handles|
        values = handles.add(gather_bytes(sources.map { |source| fixed_values(source)[0].as(Pointer(UInt8)) }, width, ranges, pool))
        fixed_array(sources[0], values, ranges.total, handles.add(gather_validity(sources, ranges, pool)))
      end
    end

    private def copy_boolean_ranges(sources : Array(ColumnArray), ranges : RowRanges, pool : MemoryPool) : ColumnArray
      Handles.collect do |handles|
        buffer = handles.add(AlignedBuffer.allocate(ValidityBitmap.words_for_bits(ranges.total).to_i64 * 8, pool: pool))
        bits = BitGatherer.new(buffer)
        bitmaps = sources.map(&.as(BooleanArray).values)
        ranges.each do |range|
          range.source < 0 ? bits.fill(false, range.length) : bits.copy(bitmaps.unsafe_fetch(range.source), range.start, range.length)
        end
        bits.finish
        validity = handles.add(gather_validity(sources, ranges, pool))
        BooleanArray.new(ValidityBitmap.new(buffer, 0, ranges.total), validity, ranges.total)
      end
    end

    private def copy_view_ranges(sources : Array(ColumnArray), ranges : RowRanges, type : V.class, pool : MemoryPool) : ColumnArray forall V
      arrays = sources.map(&.as(V))
      # Long stretches are left to the kernel that moves whole columns.
      if ranges.size > 1 && ranges.total // 64 >= ranges.size && ranges.none? { |range| range.source < 0 }
        parts = Array(ColumnArray).new(ranges.size)
        begin
          ranges.each { |range| parts << arrays[range.source].slice(range.start, range.length) }
          return concat_arrays(parts, pool)
        ensure
          parts.each(&.release)
        end
      end

      buffers = [] of AlignedBuffer
      tables = arrays.map do |array|
        base = buffers.size
        buffers.concat(array.data_buffers)
        ViewSource.new(array.null_count == 0 ? nil : array.validity, base, array.data_buffers.size)
      end
      total = ranges.total
      Handles.collect do |handles|
        # Reading views at random is much faster when nothing else happens in the loop.
        result = handles.add(gather_bytes(arrays.map(&.views_ptr.as(Pointer(UInt8))), sizeof(StringView), ranges, pool))
        validity = handles.add(gather_validity(sources, ranges, pool))
        used = Array(Bool).new(buffers.size, false)
        live = 0_i64
        target = result.as_ptr(StringView)
        ranges.each do |range|
          if range.source >= 0
            live &+= (tables.to_unsafe + range.source).value.adjust(range, target, used.to_unsafe)
          end
          target += range.length
        end
        data = finalize_view_data_buffers_with_used(result, validity, total, buffers, used, live, pool)
        data.each { |buffer| handles.add(buffer) }
        V.new(result, data, total, validity)
      end
    end

    private def copy_struct_ranges(sources : Array(ColumnArray), ranges : RowRanges, pool : MemoryPool) : ColumnArray
      first = sources[0].as(StructArray)
      Handles.collect do |handles|
        validity = handles.add(gather_validity(sources, ranges, pool))
        children = Array(ColumnArray).new(first.children.size) do |i|
          handles.add(copy_ranges(sources.map(&.as(StructArray).children[i]), ranges, pool))
        end
        StructArray.new(first.field_names.dup, children, ranges.total, validity, first.data_type)
      end
    end

    private def list_child(array : ListArray) : ColumnArray
      array.values
    end

    private def list_child(array : MapArray) : ColumnArray
      array.entries
    end

    private def new_list(type : ListArray.class, offsets, child, length, validity, data_type) : ColumnArray
      ListArray.new(offsets, child, length, validity, 0, data_type)
    end

    private def new_list(type : MapArray.class, offsets, child, length, validity, data_type) : ColumnArray
      MapArray.new(offsets, child.as(StructArray), length, validity, 0, data_type)
    end

    private def copy_list_ranges(sources : Array(ColumnArray), ranges : RowRanges, type : L.class, pool : MemoryPool) : ColumnArray forall L
      lists = sources.map(&.as(L))
      length = ranges.total
      Handles.collect do |handles|
        validity = handles.add(gather_validity(sources, ranges, pool))
        offsets = handles.add(AlignedBuffer.allocate((length.to_i64 + 1) * sizeof(Int32), pool: pool))
        target = offsets.as_ptr(Int32)
        target.value = 0
        child = RowRanges.collect(pool, Math.min(ranges.size, 1 << 20)) do |elements|
          ranges.each do |range|
            if range.source < 0
              range.length.times { |i| target[i + 1] = elements.total }
            else
              list = lists.unsafe_fetch(range.source)
              nulls = list.null_count == 0 ? nil : list.validity
              append_list_rows(list.offsets_ptr + range.start, range, list_child(list).length, nulls, elements, target)
            end
            target += range.length
          end
          copy_ranges(lists.map { |list| list_child(list).as(ColumnArray) }, elements, pool)
        end
        new_list(L, offsets, handles.add(child), length, validity, lists[0].data_type)
      end
    ensure
      Arrow.keep_alive(lists)
    end

    # Adds the elements of the rows in *range* to *elements* and writes where each ends.
    private def append_list_rows(
      offsets : Pointer(Int32), range : RowRange, child_length : Int32, nulls : ValidityBitmap?, elements : RowRanges, target : Pointer(Int32),
    ) : Nil
      if range.length > 1
        # Rows that follow each other have elements that do.
        from = offsets[0]
        base = elements.total &- from
        descents = 0
        i = 1
        while i <= range.length
          stop = offsets[i]
          descents |= offsets[i &- 1] > stop ? 1 : 0
          target[i] = stop &+ base
          i &+= 1
        end
        to = offsets[range.length]
        if from >= 0 && descents == 0 && to <= child_length
          unless nulls && hidden_elements?(offsets, range, nulls)
            elements.add(range.source, from, to &- from)
            return
          end
        elsif nulls.nil?
          # The offsets are broken: find the row for the message.
          range.length.times { |row| Offsets.range(offsets, row, child_length) }
        end
      end
      range.length.times do |row|
        unless nulls && nulls.null?(range.start &+ row)
          from, to = Offsets.range(offsets, row, child_length)
          elements.add(range.source, from, to &- from)
        end
        target[row &+ 1] = elements.total
      end
    end

    # Whether a null row has elements, which nobody can see.
    private def hidden_elements?(offsets : Pointer(Int32), range : RowRange, nulls : ValidityBitmap) : Bool
      bytes = nulls.buffer.data_ptr
      size = nulls.buffer.byte_length
      position = nulls.bit_offset.to_i64 + range.start
      row = 0
      while row < range.length
        word = ~ValidityBitmap.read_word_at(bytes, size, position + row)
        left = range.length - row
        word &= (1_u64 << left) &- 1 if left < 64
        while word != 0
          at = row &+ word.trailing_zeros_count
          return true if offsets[at] != offsets[at &+ 1]
          word &= word &- 1
        end
        break if left <= 64
        row &+= 64
      end
      false
    ensure
      Arrow.keep_alive(nulls)
    end

    private def copy_fixed_list_ranges(sources : Array(ColumnArray), ranges : RowRanges, pool : MemoryPool) : ColumnArray
      lists = sources.map(&.as(FixedSizeListArray))
      size = lists[0].list_size
      Handles.collect do |handles|
        validity = handles.add(gather_validity(sources, ranges, pool))
        child = RowRanges.collect(pool, ranges.size) do |elements|
          if size > 0
            ranges.each do |range|
              count = range.length.to_i64 * size
              raise OverflowError.new("#{count} list elements exceed Int32::MAX") if count > Int32::MAX
              range.source < 0 ? elements.add_nulls(count.to_i32) : elements.add(range.source, range.start * size, count.to_i32)
            end
          end
          copy_ranges(lists.map(&.values), elements, pool)
        end
        FixedSizeListArray.new(handles.add(child), size, ranges.total, validity, lists[0].data_type)
      end
    end

    # The elements stay where they are if a good part of them is in use. Otherwise, only the
    # lists in question are copied.
    private def copy_list_view_ranges(sources : Array(ColumnArray), ranges : RowRanges, pool : MemoryPool) : ColumnArray
      lists = sources.map(&.as(ListViewArray))
      total = ranges.total
      taken = Array(Bool).new(lists.size, false)
      live = 0_i64
      each_list_view(lists, ranges) do |_, source, from, to|
        next if source < 0
        taken[source] = true
        live += to - from
      end
      kept = 0_i64
      starts = lists.map_with_index do |list, i|
        start = kept
        kept += list.values.length if taken[i]
        start
      end

      Handles.collect do |handles|
        validity = handles.add(gather_validity(sources, ranges, pool))
        offsets = handles.add(AlignedBuffer.allocate(total.to_i64 * sizeof(Int32), pool: pool))
        sizes = handles.add(AlignedBuffer.allocate(total.to_i64 * sizeof(Int32), pool: pool))
        offsets_ptr = offsets.as_ptr(Int32)
        sizes_ptr = sizes.as_ptr(Int32)
        whole = kept <= Int32::MAX && kept <= live * (taken.count(true) > 1 ? 1 : 4)
        child = RowRanges.collect(pool) do |elements|
          lists.each_with_index { |list, i| elements.add(i, 0, list.values.length) if whole && taken[i] }
          each_list_view(lists, ranges) do |row, source, from, to|
            sizes_ptr[row] = to - from
            if source < 0
              offsets_ptr[row] = 0
            elsif whole
              offsets_ptr[row] = (starts.unsafe_fetch(source) + from).to_i32
            else
              offsets_ptr[row] = elements.total
              elements.add(source, from, to - from)
            end
          end
          copy_ranges(lists.map(&.values), elements, pool)
        end
        ListViewArray.new(offsets, sizes, handles.add(child), total, validity, lists[0].data_type)
      end
    end

    # Yields each row with its source and its elements there, or -1 for a null row.
    private def each_list_view(lists : Array(ListViewArray), ranges : RowRanges, & : Int32, Int32, Int32, Int32 ->) : Nil
      row = 0
      ranges.each do |range|
        list = range.source < 0 ? nil : lists[range.source]
        nulls = list.try(&.validity)
        range.length.times do |i|
          if list.nil? || (nulls && nulls.null?(range.start + i))
            yield row, -1, 0, 0
          else
            from, to = list.value_range(range.start + i)
            yield row, range.source, from, to
          end
          row += 1
        end
      end
    end

    private def copy_dictionary_ranges(sources : Array(ColumnArray), ranges : RowRanges, pool : MemoryPool) : ColumnArray
      dictionaries = sources.map(&.as(DictionaryArray))
      first = dictionaries[0]
      Handles.collect do |handles|
        keys = handles.add(gather_bytes(dictionaries.map(&.keys.values.data_ptr), 4, ranges, pool))
        validity = handles.add(gather_validity(sources, ranges, pool))
        if dictionaries.all? { |dictionary| same_dictionary_values?(first.values, dictionary.values) }
          values = handles.add(first.values.retain)
          translations = nil
        else
          unifier = DictionaryUnifier.new
          translations = dictionaries.map_with_index { |dictionary, i| unify_used(unifier, dictionary, i, ranges, pool).as(Slice(Int32)?) }
          values = handles.add(unifier.empty? ? first.values.slice(0, 0) : unifier.finish(pool))
        end
        translate_keys(keys.as_ptr(Int32), validity, dictionaries, translations, ranges)
        DictionaryArray.new(handles.add(Int32Array.new(keys, ranges.total, nil)), values, validity, first.data_type)
      end
    end

    # Adds the values of source *index* to *unifier*: only those in use if there are few
    # rows for a large dictionary, none if there are no rows.
    private def unify_used(unifier : DictionaryUnifier, dictionary : DictionaryArray, index : Int32, ranges : RowRanges, pool : MemoryPool) : Slice(Int32)?
      RowRanges.collect(pool) do |own|
        ranges.each { |range| own.add(0, range.start, range.length) if range.source == index }
        next nil if own.size == 0
        next unifier.add(dictionary.values) if own.total >= dictionary.values.length // 4
        used = Handles.new
        begin
          keys = used.add(gather_bytes([dictionary.keys.values.data_ptr], 4, own, pool))
          validity = used.add(gather_validity([dictionary] of ColumnArray, own, pool))
          unifier.add(dictionary.values, Int32Array.new(keys, own.total, nil), validity)
        ensure
          used.release
        end
      end
    ensure
      Arrow.keep_alive(dictionary)
    end

    # Checks the keys of valid rows and rewrites them for the merged dictionary. Null rows
    # get key 0.
    private def translate_keys(
      keys : Pointer(Int32), validity : ValidityBitmap?, dictionaries : Array(DictionaryArray), translations : Array(Slice(Int32)?)?, ranges : RowRanges,
    ) : Nil
      row = 0
      ranges.each do |range|
        size = range.source < 0 ? 0_u32 : dictionaries[range.source].values.length.to_u32
        map = translations.try(&.[range.source]) if range.source >= 0
        range.length.times do
          if validity && validity.null?(row)
            keys[row] = 0
          else
            key = keys[row]
            if key.to_u32! >= size
              raise IndexOutOfBoundsError.new("Dictionary key #{key} at row #{row} out of bounds for dictionary size #{size}")
            end
            keys[row] = map.unsafe_fetch(key) if map
          end
          row += 1
        end
      end
    end

    # Unions have no nulls of their own. A null row becomes a null of the first member that
    # may be null.
    private def null_member(union : UnionArray) : Int32
      union.data_type.child_fields.try(&.index(&.nullable?)) || 0
    end

    private def copy_union_ranges(sources : Array(ColumnArray), ranges : RowRanges, pool : MemoryPool) : ColumnArray
      unions = sources.map(&.as(UnionArray))
      first = unions[0]
      Handles.collect do |handles|
        ids = handles.add(gather_bytes(unions.map(&.type_ids.data_ptr), 1, ranges, pool))
        ids_ptr = ids.as_ptr(Int8)
        nulls = null_member(first)
        null_id = first.data_type.union_type_ids.try(&.[nulls]?) || 0_i8
        row = 0
        ranges.each do |range|
          Slice.new(ids_ptr + row, range.length).fill(null_id) if range.source < 0
          row += range.length
        end
        if first.mode.sparse?
          children = Array(ColumnArray).new(first.children.size) do |i|
            handles.add(copy_ranges(unions.map(&.children[i]), ranges, pool))
          end
          next UnionArray.new(ids, children, ranges.total, first.data_type)
        end

        offsets = handles.add(AlignedBuffer.allocate(ranges.total.to_i64 * sizeof(Int32), pool: pool))
        picks = [] of RowRanges
        begin
          first.children.size.times { picks << RowRanges.new(pool) }
          pick_members(unions, ranges, picks, nulls, offsets.as_ptr(Int32))
          children = Array(ColumnArray).new(first.children.size) do |i|
            handles.add(copy_ranges(unions.map(&.children[i]), picks[i], pool))
          end
          UnionArray.new(ids, children, ranges.total, first.data_type, offsets)
        ensure
          picks.each(&.release)
        end
      end
    end

    # Collects the rows each member of a dense union contributes, in the order of the result.
    private def pick_members(
      unions : Array(UnionArray), ranges : RowRanges, picks : Array(RowRanges), nulls : Int32, target : Pointer(Int32),
    ) : Nil
      ranges.each do |range|
        if range.source < 0
          range.length.times do |i|
            target[i] = picks[nulls].total
            picks[nulls].add_nulls(1)
          end
        else
          union = unions[range.source]
          ids = union.type_ids_ptr + range.start
          offsets = union.offsets_ptr?.not_nil! + range.start
          range.length.times do |i|
            member = union.child_index_of(ids[i])
            child = union.children.unsafe_fetch(member)
            unless 0 <= offsets[i] < child.length
              raise ValidationError.new("Union row #{range.start + i} refers to element #{offsets[i]} of a child with #{child.length}")
            end
            target[i] = picks[member].total
            picks[member].add(range.source, offsets[i], 1)
          end
        end
        target += range.length
      end
    ensure
      Arrow.keep_alive(unions)
    end

    private def copy_run_ranges(sources : Array(ColumnArray), ranges : RowRanges, pool : MemoryPool) : ColumnArray
      arrays = sources.map(&.as(RunEndEncodedArray))
      type = arrays[0].data_type
      ends = TypedBufferBuilder(Int32).new(Math.min(ranges.size, 1 << 20), pool: pool)
      begin
        RowRanges.collect(pool) do |values|
          last = {-2, 0}
          row = 0
          ranges.each do |range|
            stop = row + range.length
            if range.source < 0
              if last[0] == RowRange::NULLS
                ends[ends.size - 1] = stop
              else
                ends.append(stop)
                values.add_nulls(1)
                last = {RowRange::NULLS, 0}
              end
            else
              array = arrays[range.source]
              run = array.physical_index(range.start)
              position = range.start
              while row < stop
                run_stop = Math.min(array.run_end(run) - array.offset, range.start.to_i64 + range.length)
                raise ValidationError.new("Run ends do not increase at run #{run}") if run_stop <= position
                row += run_stop.to_i32 - position
                position = run_stop.to_i32
                if last == {range.source, run}
                  ends[ends.size - 1] = row
                else
                  ends.append(row)
                  values.add(range.source, run, 1)
                  last = {range.source, run}
                end
                run += 1
                raise ValidationError.new("Runs end before row #{position}") if row < stop && run >= array.run_ends.length
              end
            end
            row = stop
          end
          Handles.collect do |handles|
            run_ends = handles.add(new_run_ends(type.run_end_type, ends, pool))
            RunEndEncodedArray.new(run_ends, handles.add(copy_ranges(arrays.map(&.values), values, pool)), ranges.total, 0, type).as(ColumnArray)
          end
        end
      ensure
        ends.release
      end
    end

    private def new_run_ends(type : DataType, ends : TypedBufferBuilder(Int32), pool : MemoryPool) : ColumnArray
      count = ends.length
      case type.kind
      when .int16?
        if count > 0 && ends.data_ptr[count - 1] > Int16::MAX
          raise OverflowError.new("#{ends.data_ptr[count - 1]} rows do not fit Int16 run ends")
        end
        narrow = AlignedBuffer.allocate(count.to_i64 * 2, pool: pool)
        count.times { |i| narrow.as_ptr(Int16)[i] = ends.data_ptr[i].to_i16! }
        Int16Array.new(narrow, count)
      when .int32?
        same = AlignedBuffer.allocate(count.to_i64 * 4, pool: pool)
        ends.data_ptr.copy_to(same.as_ptr(Int32), count)
        Int32Array.new(same, count)
      else
        wide = AlignedBuffer.allocate(count.to_i64 * 8, pool: pool)
        count.times { |i| wide.as_ptr(Int64)[i] = ends.data_ptr[i].to_i64 }
        Int64Array.new(wide, count)
      end
    ensure
      Arrow.keep_alive(ends)
    end
  end
end
