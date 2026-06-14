defmodule Viplite.TensorTest do
  use ExUnit.Case, async: true

  alias Viplite.{Tensor, TensorSpec}

  describe "format and quantization code mappings" do
    test "round-trips all known data formats" do
      formats = [
        {:fp32, 0},
        {:fp16, 1},
        {:uint8, 2},
        {:int8, 3},
        {:uint16, 4},
        {:int16, 5},
        {:bf16, 7},
        {:int32, 8},
        {:uint32, 9},
        {:int64, 10},
        {:uint64, 11},
        {:fp64, 12},
        {:int4, 13},
        {:uint4, 14},
        {:bool8, 16}
      ]

      for {atom, code} <- formats do
        assert Tensor.data_format_from_code(code) == atom
        assert Tensor.data_format_to_code(atom) == {:ok, code}
      end

      assert Tensor.data_format_from_code(99) == {:unknown, 99}
      assert Tensor.data_format_to_code({:unknown, 99}) == {:ok, 99}
      assert Tensor.data_format_to_code(:bogus) == {:error, :unsupported_format}
    end

    test "round-trips quantization formats" do
      for {atom, code} <- [{:none, 0}, {:dfp, 1}, {:affine, 2}, {:affine_symmetric, 3}] do
        assert Tensor.quant_format_from_code(code) == atom
        assert Tensor.quant_format_to_code(atom) == {:ok, code}
      end

      assert Tensor.quant_format_from_code(42) == {:unknown, 42}
      assert Tensor.quant_format_to_code(:invalid) == {:error, :unsupported_quant_format}
    end
  end

  describe "byte_size/2 and validate_binary/2" do
    test "matches VIPLite dimension-0 bit-packing size calculation" do
      assert Tensor.byte_size([8, 8, 1, 1], :fp16) == {:ok, 128}
      assert Tensor.byte_size([6, 6, 2, 1], :fp16) == {:ok, 144}
      assert Tensor.byte_size([224, 224, 3, 1], :uint8) == {:ok, 150_528}
      # 4-bit packing rounds dim0 bits up to full bytes: ceil(7 * 4 / 8) * 4 = 4 * 4 = 16
      assert Tensor.byte_size([7, 4], :int4) == {:ok, 16}
      assert Tensor.byte_size([8, 4], :uint4) == {:ok, 16}
      assert Tensor.byte_size([], :fp16) == {:error, :invalid_dims}
    end

    test "validates binary sizes against TensorSpec and {dims, format}" do
      spec = %TensorSpec{
        index: 0,
        name: "out",
        dims: [6, 6, 2, 1],
        data_format: :fp16,
        quant_format: :none,
        byte_size: 144
      }

      assert TensorSpec.element_count(spec) == 72
      assert Tensor.validate_binary(:binary.copy(<<0>>, 144), spec) == :ok

      assert Tensor.validate_binary(<<1, 2, 3>>, spec) ==
               {:error, {:byte_size_mismatch, expected: 144, actual: 3}}

      assert Tensor.validate_binary(:binary.copy(<<0>>, 128), {[8, 8, 1, 1], :fp16}) == :ok
    end
  end

  describe "encode/2 and decode/2" do
    test "round-trips integer and boolean formats" do
      assert {:ok, bin} = Tensor.encode([0, 127, 255], :uint8)
      assert Tensor.decode(bin, :uint8) == {:ok, [0, 127, 255]}
      assert {:error, {:value_out_of_range, 256}} = Tensor.encode([256], :uint8)

      assert {:ok, bin} = Tensor.encode([-128, 0, 127], :int8)
      assert Tensor.decode(bin, :int8) == {:ok, [-128, 0, 127]}

      assert {:ok, bin} = Tensor.encode([-32_768, 0, 32_767], :int16)
      assert Tensor.decode(bin, :int16) == {:ok, [-32_768, 0, 32_767]}

      assert {:ok, bin} = Tensor.encode([0, 1000, 65_535], :uint16)
      assert Tensor.decode(bin, :uint16) == {:ok, [0, 1000, 65_535]}

      assert {:ok, bin} = Tensor.encode([-100_000, 0, 100_000], :int32)
      assert Tensor.decode(bin, :int32) == {:ok, [-100_000, 0, 100_000]}

      assert {:ok, bin} = Tensor.encode([0, 4_000_000_000], :uint32)
      assert Tensor.decode(bin, :uint32) == {:ok, [0, 4_000_000_000]}

      assert {:ok, bin} = Tensor.encode([true, false, 1, 0], :bool8)
      assert Tensor.decode(bin, :bool8) == {:ok, [1, 0, 1, 0]}

      assert Tensor.decode(<<1, 2, 3>>, :int16) == {:error, :unaligned_binary}
    end

    test "round-trips fp16 including subnormals, negative zero, and hardware Conv/ReLU values" do
      # Exact IEEE-754 half-precision bit patterns
      assert Tensor.encode_fp16(0.0) == <<0x00, 0x00>>
      assert Tensor.encode_fp16(-0.0) == <<0x00, 0x80>>
      assert Tensor.encode_fp16(1.0) == <<0x00, 0x3C>>
      assert Tensor.encode_fp16(-2.0) == <<0x00, 0xC0>>
      assert Tensor.encode_fp16(0.5) == <<0x00, 0x38>>
      assert Tensor.encode_fp16(0.0625) == <<0x00, 0x2C>>
      assert Tensor.encode_fp16(1.125) == <<0x80, 0x3C>>
      assert Tensor.encode_fp16(65_504.0) == <<0xFF, 0x7B>>

      # Smallest positive subnormal: 2^-24
      smallest_subnormal = :math.pow(2.0, -24)
      assert Tensor.encode_fp16(smallest_subnormal) == <<0x01, 0x00>>
      assert {:ok, decoded_sub} = Tensor.decode_fp16(<<0x01, 0x00>>)
      assert_in_delta decoded_sub, smallest_subnormal, 1.0e-12

      # Non-finite FP16 (+Inf, NaN)
      assert Tensor.decode_fp16(<<0x00, 0x7C>>) == {:error, :non_finite_float}
      assert Tensor.decode_fp16(<<0x01, 0x7E>>) == {:error, :non_finite_float}

      # Verified FP16 Conv/ReLU ramp prefix bytes
      ramp_prefix = <<0x00, 0x2C, 0x00, 0x00, 0x80, 0x3C, 0x80, 0x3C, 0x00, 0x2C, 0x80, 0x3C>>
      expected = [0.0625, 0.0, 1.125, 1.125, 0.0625, 1.125]
      assert {:ok, ^expected} = Tensor.decode(ramp_prefix, :fp16)
      assert {:ok, ^ramp_prefix} = Tensor.encode(expected, :fp16)
    end

    test "round-trips bf16, fp32, and fp64" do
      assert {:ok, bin} = Tensor.encode([0.0, 1.0, -3.5, 16.0], :bf16)
      assert {:ok, vals_bf16} = Tensor.decode(bin, :bf16)
      assert vals_bf16 == [0.0, 1.0, -3.5, 16.0]
      assert Tensor.decode_bf16(<<0x80, 0x7F>>) == {:error, :non_finite_float}

      assert {:ok, bin32} = Tensor.encode([0.25, -1.5, 42.125], :fp32)
      assert {:ok, vals32} = Tensor.decode(bin32, :fp32)
      assert vals32 == [0.25, -1.5, 42.125]

      assert {:ok, bin64} = Tensor.encode([0.125, -99.5], :fp64)
      assert {:ok, [0.125, -99.5]} = Tensor.decode(bin64, :fp64)
    end
  end

  describe "quantize/2 and dequantize/2" do
    test "handles asymmetric affine uint8 quantization and clamping" do
      spec = %TensorSpec{
        index: 0,
        name: "logits",
        dims: [4],
        data_format: :uint8,
        quant_format: :affine,
        scale: 0.001625,
        zero_point: 128,
        byte_size: 4
      }

      assert {:ok, qbin} = Tensor.quantize([-10.0, -0.208, 0.0, 0.206375], spec)
      assert qbin == <<0, 0, 128, 255>>

      assert {:ok, deq} = Tensor.dequantize(<<0, 128, 255, 129>>, spec)
      assert_in_delta Enum.at(deq, 0), -128 * 0.001625, 1.0e-7
      assert_in_delta Enum.at(deq, 1), 0.0, 1.0e-7
      assert_in_delta Enum.at(deq, 2), 127 * 0.001625, 1.0e-7
      assert_in_delta Enum.at(deq, 3), 0.001625, 1.0e-7

      assert Tensor.quantize([1.0], data_format: :uint8, quant_format: :affine, scale: 0.0) ==
               {:error, :invalid_scale}
    end

    test "handles dynamic fixed-point (DFP) quantization for positive and negative fl" do
      spec_pos = %TensorSpec{
        index: 0,
        name: "dfp_pos",
        dims: [4],
        data_format: :int8,
        quant_format: :dfp,
        fixed_point_pos: 4,
        byte_size: 4
      }

      # 2^4 = 16; -10.0 saturates to -128, 0.5 -> 8, -1.25 -> -20, 10.0 saturates to 127
      assert {:ok, bin} = Tensor.quantize([-10.0, 0.5, -1.25, 10.0], spec_pos)
      assert bin == <<-128::signed-8, 8::signed-8, -20::signed-8, 127::signed-8>>
      assert {:ok, [-8.0, 0.5, -1.25, 7.9375]} = Tensor.dequantize(bin, spec_pos)

      # Negative fixed_point_pos: fl = -2 -> scale = 2^-2 = 0.25 (q = round(x / 4), deq = q * 4)
      spec_neg = %TensorSpec{
        index: 0,
        name: "dfp_neg",
        dims: [3],
        data_format: :int16,
        quant_format: :dfp,
        fixed_point_pos: -2,
        byte_size: 6
      }

      assert {:ok, bin_neg} = Tensor.quantize([-8.0, 0.0, 12.0], spec_neg)
      assert bin_neg == <<-2::signed-little-16, 0::signed-little-16, 3::signed-little-16>>
      assert {:ok, vals_neg} = Tensor.dequantize(bin_neg, spec_neg)
      assert vals_neg == [-8.0, 0.0, 12.0]
    end

    test "validates element count on quantize and byte size on dequantize" do
      spec = %TensorSpec{
        index: 0,
        name: "x",
        dims: [2, 2],
        data_format: :fp16,
        quant_format: :none,
        byte_size: 8
      }

      assert Tensor.quantize([1.0, 2.0], spec) ==
               {:error, {:element_count_mismatch, expected: 4, actual: 2}}

      assert Tensor.dequantize(<<0, 0>>, spec) ==
               {:error, {:byte_size_mismatch, expected: 8, actual: 2}}
    end
  end
end
