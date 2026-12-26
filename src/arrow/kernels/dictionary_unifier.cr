require "arrow-array"
require "./take"

module Arrow
  # Merges dictionaries into one that holds every distinct value once, and tells how
  # the keys of each dictionary translate to it.
  #
  # Values are compared bit by bit: `-0.0` and `0.0`, or NaNs with different payloads,
  # stay separate entries, so decoding a translated key gives back the exact value.
  # All null values share one entry. The first dictionary keeps its keys.
  #
  # ```
  # unifier = Arrow::DictionaryUnifier.new
  # unifier.add(first.values)                # => nil, keys stay as they are
  # translation = unifier.add(second.values) # => Slice[1, 2]
  # merged = unifier.finish(pool)
  # ```
  class DictionaryUnifier
    # Translation of a key whose value was not looked up.
    UNUSED = -1

    @table : Pointer(Int32) = Pointer(Int32).null
    @mask = 0_i64
    @hashes = [] of UInt64
    @cells = [] of Bytes
    @null_index = UNUSED
    # Source of each run of merged values: a dictionary and the indices taken from
    # it, or `nil` for all of them. The caller keeps the dictionaries alive.
    @chunks = [] of {ColumnArray, Array(UInt32)?}
    @first : ColumnArray?
    @hashed = false

    # Number of values in the merged dictionary so far.
    getter size : Int32 = 0

    @@seed : UInt64 = Random::Secure.rand(UInt64) | 1

    # Whether no dictionary has been added.
    def empty? : Bool
      @first.nil?
    end

    # Adds a dictionary and returns the merged index of each of its values, or `nil`
    # if they are unchanged. *values* must stay alive until `#finish`.
    #
    # With *keys*, only the values they refer to are added; other positions of the
    # translation are `UNUSED`. This is cheaper for few rows with a large dictionary.
    def add(values : ColumnArray, keys : Int32Array? = nil, validity : ValidityBitmap? = nil) : Slice(Int32)?
      if (first = @first) && values.data_type != first.data_type
        raise TypeError.new("Cannot unify dictionaries of #{first.data_type} and #{values.data_type}")
      end

      if @first.nil?
        @first = values
        if keys.nil?
          @chunks << {values, nil}
          @size = values.length
          return nil
        end
      elsif keys.nil? && prefix_of_first?(values)
        return nil
      end

      hash_first unless @hashed
      translation = Slice(Int32).new(values.length, UNUSED)
      taken = [] of UInt32
      if keys
        key_ptr = keys.values_ptr
        keys.length.times do |row|
          next if validity && validity.null?(row)
          key = key_ptr[row]
          raise IndexOutOfBoundsError.new("Dictionary key #{key} out of bounds for dictionary size #{values.length}") unless 0 <= key < values.length
          translation[key] = insert(values, key, taken) if translation.unsafe_fetch(key) == UNUSED
        end
      else
        values.length.times { |i| translation[i] = insert(values, i, taken) }
      end
      @chunks << {values, taken} unless taken.empty?
      translation
    ensure
      Arrow.keep_alive(keys)
    end

    # Builds the merged dictionary.
    def finish(pool : MemoryPool = MemoryPool.default) : ColumnArray
      first = @first
      raise ArgumentError.new("DictionaryUnifier has no dictionary") unless first
      parts = Array(ColumnArray).new(@chunks.size)
      begin
        @chunks.each do |values, indices|
          if indices
            selection = SelectionVector.from_indices(indices, pool: pool)
            begin
              parts << Kernels.take(values, selection, pool)
            ensure
              selection.release
            end
          else
            parts << values.retain
          end
        end
        parts.empty? ? first.slice(0, 0) : Kernels.concat_arrays(parts, pool)
      ensure
        parts.each(&.release)
      end
    end

    # Batches of one stream often carry equal copies of a dictionary, or grow it at
    # the end; an equal prefix needs no hashing.
    private def prefix_of_first?(values : ColumnArray) : Bool
      base = @chunks.first?
      return false if base.nil? || base[1] || values.length > base[0].length
      first = base[0]
      return false if values.data_type.nested? || values.is_a?(ConstantArray) || values.is_a?(DictionaryArray)
      (0...values.length).all? do |i|
        null = values.null?(i)
        null == first.null?(i) && (null || cell(values, i) == cell(first, i))
      end
    end

    private def hash_first : Nil
      @hashed = true
      return if @chunks.empty?
      values = @chunks[0][0]
      @size = 0
      grow(values.length)
      # A repeated value keeps its own key; look-ups find its first occurrence.
      values.length.times do |i|
        if null_cell?(values, i)
          @null_index = i if @null_index == UNUSED
          @hashes << 0_u64
          @cells << Bytes.empty
        else
          bytes = cell(values, i)
          hash = hash_bytes(bytes)
          slot = find_slot(hash, bytes)
          @table[slot] = @size if @table[slot] == UNUSED
          @hashes << hash
          @cells << bytes
        end
        @size += 1
      end
    end

    private def insert(values : ColumnArray, index : Int32, taken : Array(UInt32)) : Int32
      if null_cell?(values, index)
        return @null_index if @null_index != UNUSED
        @null_index = @size
        hash = 0_u64
        bytes = Bytes.empty
      else
        grow(@size + 1) if @size.to_i64 * 2 >= @mask
        bytes = cell(values, index)
        hash = hash_bytes(bytes)
        slot = find_slot(hash, bytes)
        found = @table[slot]
        return found if found != UNUSED
        @table[slot] = @size
      end
      raise OverflowError.new("Merged dictionary size exceeds Int32::MAX") if @size == Int32::MAX
      @hashes << hash
      @cells << bytes
      taken << index.to_u32!
      @size += 1
      @size - 1
    end

    # Slot that holds *bytes*, or the free slot where they belong.
    private def find_slot(hash : UInt64, bytes : Bytes) : Int64
      slot = (hash & @mask).to_i64!
      while (entry = @table[slot]) != UNUSED
        break if @hashes.unsafe_fetch(entry) == hash && @cells.unsafe_fetch(entry) == bytes
        slot = (slot &+ 1) & @mask
      end
      slot
    end

    private def grow(count : Int32) : Nil
      capacity = Math.pw2ceil(Math.max(count.to_i64 * 4, 64_i64))
      @mask = capacity - 1
      @table = Pointer(Int32).malloc(capacity)
      @table.map!(capacity) { UNUSED }
      @size.times do |entry|
        next if @cells[entry].to_unsafe.null? # a null value
        slot = find_slot(@hashes[entry], @cells[entry])
        @table[slot] = entry if @table[slot] == UNUSED
      end
    end

    private def hash_bytes(bytes : Bytes) : UInt64
      ptr = bytes.to_unsafe
      size = bytes.size
      hash = @@seed ^ size.to_u64!
      while size > 8
        hash = mix(hash ^ load(ptr, 8))
        ptr += 8
        size &-= 8
      end
      mix(hash ^ load(ptr, size))
    end

    @[AlwaysInline]
    private def mix(word : UInt64) : UInt64
      product = word.to_u128! &* 0x9E37_79B9_7F4A_7C15_u64
      (product >> 64).to_u64! ^ product.to_u64! ^ (word >> 32)
    end

    @[AlwaysInline]
    private def load(ptr : Pointer(UInt8), size : Int32) : UInt64
      word = 0_u64
      ptr.copy_to(pointerof(word).as(Pointer(UInt8)), size) if size > 0
      word
    end

    private def null_cell?(values : ColumnArray, index : Int32) : Bool
      # Members of a union that are null stay apart by their type id.
      return false if values.is_a?(UnionArray)
      return true if values.null?(index)
      case values
      when ConstantArray      then null_cell?(values.value, 0)
      when DictionaryArray    then null_cell?(values.values, checked_key(values, index))
      when RunEndEncodedArray then null_cell?(values.values, values.physical_index(index))
      else                         false
      end
    end

    private def checked_key(array : DictionaryArray, index : Int32) : Int32
      key = array.key_at(index)
      return key if 0 <= key < array.values.length
      raise IndexOutOfBoundsError.new("Dictionary key #{key} out of bounds for dictionary size #{array.values.length}")
    end

    # Bytes that identify a non-null value among values of the same type. They point
    # into the array where possible.
    private def cell(values : ColumnArray, index : Int32) : Bytes
      case values
      when PrimitiveArray
        width = values.data_type.primitive_byte_width.not_nil!
        Bytes.new(values.values.data_ptr + index.to_i64 * width, width)
      when Utf8ViewArray, BinaryViewArray
        values.raw_bytes(index)
      when Decimal128Array
        Bytes.new(values.values.data_ptr + index.to_i64 * sizeof(Int128), sizeof(Int128))
      when FixedSizeBinaryArray
        values.raw_bytes(index)
      when IntervalArray
        width = values.byte_width.to_i32
        Bytes.new(values.values.data_ptr + index.to_i64 * width, width)
      else
        io = IO::Memory.new
        write_cell(io, values, index)
        io.to_slice
      end
    end

    # Unambiguous bytes of any value, nested values and nulls included.
    private def write_cell(io : IO::Memory, values : ColumnArray, index : Int32) : Nil
      if null_cell?(values, index)
        io.write_byte(0_u8)
        return
      end
      case values
      when ConstantArray
        write_cell(io, values.value, 0)
      when DictionaryArray
        write_cell(io, values.values, checked_key(values, index))
      when RunEndEncodedArray
        write_cell(io, values.values, values.physical_index(index))
      when UnionArray
        child, row = values.locate(index)
        io.write_byte(1_u8)
        io.write_byte(values.type_id(index).to_u8!)
        write_cell(io, child, row)
      when BooleanArray
        io.write_byte(values.raw_value(index) ? 2_u8 : 1_u8)
      when ListArray, ListViewArray, FixedSizeListArray
        from, to = values.value_range(index)
        write_cells(io, values.values, from, to)
      when MapArray
        from, to = values.entry_range(index)
        write_cells(io, values.entries, from, to)
      when StructArray
        io.write_byte(1_u8)
        values.children.each { |child| write_cell(io, child, index) }
      when PrimitiveArray, Decimal128Array, IntervalArray, FixedSizeBinaryArray, Utf8ViewArray, BinaryViewArray
        bytes = cell(values, index)
        io.write_byte(1_u8)
        io.write_bytes(bytes.size, IO::ByteFormat::LittleEndian)
        io.write(bytes)
      else
        raise UnsupportedError.new("Cannot unify dictionaries of #{values.data_type}")
      end
    end

    private def write_cells(io : IO::Memory, values : ColumnArray, from : Int32, to : Int32) : Nil
      io.write_byte(1_u8)
      io.write_bytes(to - from, IO::ByteFormat::LittleEndian)
      (from...to).each { |i| write_cell(io, values, i) }
    end
  end
end
