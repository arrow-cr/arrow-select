require "./spec_helper"
require "arrow-buffer/arrow/eager_gc"

# Arguments that nothing else refers to may be collected while a kernel runs, together with
# their memory. Only optimised builds do so (`crystal spec --release`).

private ROWS = 300

private module Temporary
  # Not inlined, or the caller may still have the address of the result on its stack.
  @[NoInline]
  def self.column(name : String) : Arrow::ColumnArray
    case name
    when "Int16"           then Arrow::Int16Array.from_nullable(Array(Int16?).new(ROWS) { |i| i % 5 == 0 ? nil : i.to_i16 })
    when "Int64"           then Arrow::Int64Array.from_nullable(Array(Int64?).new(ROWS) { |i| i % 5 == 0 ? nil : i.to_i64 })
    when "Boolean"         then Arrow::BooleanArray.from_nullable(Array(Bool?).new(ROWS) { |i| i % 5 == 0 ? nil : i % 3 == 0 })
    when "Decimal128"      then Arrow::Decimal128Array.from_nullable(Array(Int128?).new(ROWS) { |i| i % 5 == 0 ? nil : i.to_i128 }, 20, 2)
    when "FixedSizeBinary" then Arrow::FixedSizeBinaryArray.from_nullable(Array(Bytes?).new(ROWS) { |i| i % 5 == 0 ? nil : Bytes.new(3, (i % 200).to_u8) }, 3)
    when "Interval"        then Arrow::IntervalArray.from_year_month(Array(Int32?).new(ROWS) { |i| i % 5 == 0 ? nil : i })
    when "Dictionary"
      keys = Arrow::Int32Array.from_nullable(Array(Int32?).new(ROWS) { |i| i % 5 == 0 ? nil : i % 4 })
      Arrow::DictionaryArray.new(keys, Arrow::Utf8ViewArray.from_values(["a", "b", "a longer value than fits", "d"]))
    else
      Arrow::Utf8ViewArray.from_nullable(Array(String?).new(ROWS) { |i| i % 5 == 0 ? nil : "a value of some length #{i}" })
    end
  end

  @[NoInline]
  def self.rows : Arrow::SelectionVector
    Arrow::SelectionVector.from_indices(Array(UInt32).new(1000) { |i| (i * 7 % ROWS).to_u32 })
  end

  @[NoInline]
  def self.mask : Arrow::BooleanArray
    Arrow::BooleanArray.from_values(Array(Bool).new(ROWS) { |i| i % 3 != 0 })
  end

  @[NoInline]
  def self.take(name : String) : Arrow::ColumnArray
    Arrow::Kernels.take(column(name), rows)
  end

  @[NoInline]
  def self.filter(name : String) : Arrow::ColumnArray
    Arrow::Kernels.filter(column(name), mask)
  end

  @[NoInline]
  def self.concat(name : String) : Arrow::ColumnArray
    Arrow::Kernels.concat_arrays([column(name), column(name)] of Arrow::ColumnArray)
  end
end

describe "Arrow::Kernels with temporary arguments" do
  %w[Int16 Int64 Boolean Decimal128 FixedSizeBinary Interval Dictionary Utf8].each do |name|
    it "selects rows of a #{name} column" do
      column, rows, mask = Temporary.column(name), Temporary.rows, Temporary.mask
      taken = Arrow::Kernels.take(column, rows)
      filtered = Arrow::Kernels.filter(column, mask)
      joined = Arrow::Kernels.concat_arrays([column, column] of Arrow::ColumnArray)
      Arrow::EagerGC.run do
        Temporary.take(name).value_equal?(taken).should be_true
        Temporary.filter(name).value_equal?(filtered).should be_true
        Temporary.concat(name).value_equal?(joined).should be_true
      end
      Arrow.keep_alive(column, rows, mask)
    end
  end
end
