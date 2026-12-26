require "arrow-array"
require "./take"
require "./concat"
require "./gather"

module Arrow
  module Kernels
    extend self

    # Gathers rows from several arrays of one type in any order: row `i` of the result
    # is `arrays[a][r]` where `indices[i] == {a, r}`. Different dictionaries are merged.
    # The cost depends on the number of indices, not on the length of the arrays.
    #
    # ```
    # Arrow::Kernels.interleave([a, b] of Arrow::ColumnArray, [{0, 2}, {1, 0}, {0, 0}])
    # ```
    def interleave(
      arrays : Array(ColumnArray),
      indices : Array({Int32, Int32}),
      pool : MemoryPool = MemoryPool.default,
    ) : ColumnArray
      raise ArgumentError.new("Cannot interleave empty array list") if arrays.empty?
      with_materialized(arrays, pool) do |sources|
        RowRanges.collect(pool, Math.min(indices.size, 1 << 20)) do |ranges|
          indices.each_with_index do |(array, row), i|
            unless 0 <= array < arrays.size && 0 <= row < arrays[array].length
              raise IndexOutOfBoundsError.new("interleave index {#{array}, #{row}} at row #{i} is out of bounds")
            end
            ranges.add(array, row, 1)
          end
          gather_ranges(sources, ranges, pool)
        end
      end
    end
  end
end
