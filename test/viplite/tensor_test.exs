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

  describe "byte_size/2, TensorSpec helpers, and validate_binary/2" do
    test "matches VIPLite dimension-0 bit-packing size calculation and rejects empty/zero dims" do
      assert Tensor.byte_size([8, 8, 1, 1], :fp16) == {:ok, 128}
      assert Tensor.byte_size([6, 6, 2, 1], :fp16) == {:ok, 144}
      assert Tensor.byte_size([224, 224, 3, 1], :uint8) == {:ok, 150_528}
      # 4-bit packing rounds dim0 bits up to full bytes: ceil(7 * 4 / 8) * 4 = 4 * 4 = 16
      assert Tensor.byte_size([7, 4], :int4) == {:ok, 16}
      assert Tensor.byte_size([8, 4], :uint4) == {:ok, 16}
      assert Tensor.byte_size([], :fp16) == {:error, :invalid_dims}
      assert Tensor.byte_size([0, 4], :uint8) == {:error, :invalid_dims}
      assert Tensor.byte_size([4, 0], :uint8) == {:error, :invalid_dims}
    end

    test "validates binary sizes and exposes nx_shape and quantized? on TensorSpec" do
      spec = %TensorSpec{
        index: 0,
        name: "out",
        dims: [6, 6, 2, 1],
        data_format: :fp16,
        quant_format: :none,
        byte_size: 144
      }

      assert spec.scale == 1.0
      assert TensorSpec.element_count(spec) == 72
      assert TensorSpec.nx_shape(spec) == {1, 2, 6, 6}
      assert TensorSpec.quantized?(spec) == false
      assert TensorSpec.quantized?(%{spec | quant_format: :affine}) == true
      assert Tensor.validate_binary(:binary.copy(<<0>>, 144), spec) == :ok

      assert Tensor.validate_binary(<<1, 2, 3>>, spec) ==
               {:error, {:byte_size_mismatch, expected: 144, actual: 3}}

      assert Tensor.validate_binary(:binary.copy(<<0>>, 128), {[8, 8, 1, 1], :fp16}) == :ok
    end
  end

  describe "encode/2 and decode/3" do
    test "round-trips integer and boolean formats including int64 and uint64" do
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

      assert {:ok, bin} = Tensor.encode([-9_000_000_000_000, 9_000_000_000_000], :int64)
      assert Tensor.decode(bin, :int64) == {:ok, [-9_000_000_000_000, 9_000_000_000_000]}

      assert {:ok, bin} = Tensor.encode([0, 18_000_000_000_000_000_000], :uint64)
      assert Tensor.decode(bin, :uint64) == {:ok, [0, 18_000_000_000_000_000_000]}

      assert {:ok, bin} = Tensor.encode([true, false, 1, 0], :bool8)
      assert Tensor.decode(bin, :bool8) == {:ok, [1, 0, 1, 0]}

      assert Tensor.decode(<<1, 2, 3>>, :int16) == {:error, :unaligned_binary}
    end

    test "round-trips fp16 including subnormals, boundary rounding, overflow saturation, and negative zero" do
      # Exact IEEE-754 half-precision bit patterns
      assert Tensor.encode_fp16(0.0) == <<0x00, 0x00>>
      assert Tensor.encode_fp16(-0.0) == <<0x00, 0x80>>
      assert Tensor.encode_fp16(1.0) == <<0x00, 0x3C>>
      assert Tensor.encode_fp16(-2.0) == <<0x00, 0xC0>>
      assert Tensor.encode_fp16(0.5) == <<0x00, 0x38>>
      assert Tensor.encode_fp16(0.0625) == <<0x00, 0x2C>>
      assert Tensor.encode_fp16(1.125) == <<0x80, 0x3C>>
      assert Tensor.encode_fp16(65_504.0) == <<0xFF, 0x7B>>

      # Overflow saturation without crashing on huge floats or bignums
      assert Tensor.encode_fp16(1.0e40) == <<0x00, 0x7C>>
      assert Tensor.encode_fp16(-1.0e40) == <<0x00, 0xFC>>
      assert Tensor.encode_fp16(Integer.pow(10, 400)) == <<0x00, 0x7C>>
      assert Tensor.encode_fp16(-Integer.pow(10, 400)) == <<0x00, 0xFC>>

      # Smallest positive subnormal (2^-24) and exact unbiased == -25 rounding boundary
      smallest_subnormal = :math.pow(2.0, -24)
      assert Tensor.encode_fp16(smallest_subnormal) == <<0x01, 0x00>>
      # 0.75 * 2^-24 has unbiased == -25 and MUST round up to 0x0001
      assert Tensor.encode_fp16(0.75 * smallest_subnormal) == <<0x01, 0x00>>
      # Exact tie 0.5 * 2^-24 rounds to even (0x0000)
      assert Tensor.encode_fp16(0.5 * smallest_subnormal) == <<0x00, 0x00>>
      assert Tensor.encode_fp16(-1.0e-300) == <<0x00, 0x80>>
      assert {:ok, decoded_sub} = Tensor.decode_fp16(<<0x01, 0x00>>)
      assert_in_delta decoded_sub, smallest_subnormal, 1.0e-12

      # Non-finite FP16 (+Inf, -Inf, NaN)
      assert Tensor.decode_fp16(<<0x00, 0x7C>>) == {:error, :non_finite_float}
      assert Tensor.decode_fp16(<<0x01, 0x7E>>) == {:error, :non_finite_float}
      assert Tensor.decode_fp16(<<0x00, 0x7C>>, non_finite: :zero) == {:ok, 0.0}
      assert Tensor.decode_fp16(<<0x00, 0x7C>>, non_finite: :atoms) == {:ok, :infinity}
      assert Tensor.decode_fp16(<<0x00, 0xFC>>, non_finite: :atoms) == {:ok, :neg_infinity}
      assert Tensor.decode_fp16(<<0x01, 0x7E>>, non_finite: :atoms) == {:ok, :nan}

      # Verified FP16 Conv/ReLU ramp prefix bytes
      ramp_prefix = <<0x00, 0x2C, 0x00, 0x00, 0x80, 0x3C, 0x80, 0x3C, 0x00, 0x2C, 0x80, 0x3C>>
      expected = [0.0625, 0.0, 1.125, 1.125, 0.0625, 1.125]
      assert {:ok, ^expected} = Tensor.decode(ramp_prefix, :fp16)
      assert {:ok, ^ramp_prefix} = Tensor.encode(expected, :fp16)
    end

    test "round-trips bf16, fp32, and fp64 with overflow safety and non_finite modes" do
      assert {:ok, bin} = Tensor.encode([0.0, 1.0, -3.5, 16.0], :bf16)
      assert Tensor.decode(bin, :bf16) == {:ok, [0.0, 1.0, -3.5, 16.0]}

      # BF16 overflow saturation without crash
      assert Tensor.encode_bf16(1.0e40) == <<0x80, 0x7F>>
      assert Tensor.encode_bf16(-1.0e40) == <<0x80, 0xFF>>
      assert Tensor.encode_bf16(Integer.pow(10, 400)) == <<0x80, 0x7F>>
      assert Tensor.encode_bf16(-0.0) == <<0x00, 0x80>>

      # Non-finite BF16
      bf16_nf = <<0x80, 0x7F, 0x80, 0xFF, 0xC1, 0x7F, 0x80, 0x3F>>
      assert Tensor.decode(bf16_nf, :bf16) == {:error, :non_finite_float}
      assert Tensor.decode(bf16_nf, :bf16, non_finite: :zero) == {:ok, [0.0, 0.0, 0.0, 1.0]}

      assert Tensor.decode(bf16_nf, :bf16, non_finite: :atoms) ==
               {:ok, [:infinity, :neg_infinity, :nan, 1.0]}

      # Non-finite FP32
      fp32_nf = <<1.0::float-little-32, 0, 0, 0x80, 0x7F, 0, 0, 0x80, 0xFF, 1, 0, 0xC0, 0x7F>>
      assert Tensor.decode(fp32_nf, :fp32) == {:error, :non_finite_float}
      assert Tensor.decode(fp32_nf, :fp32, non_finite: :zero) == {:ok, [1.0, 0.0, 0.0, 0.0]}

      assert Tensor.decode(fp32_nf, :fp32, non_finite: :atoms) ==
               {:ok, [1.0, :infinity, :neg_infinity, :nan]}

      # Non-finite FP64
      fp64_nf = <<0, 0, 0, 0, 0, 0, 0xF0, 0x7F, 2.5::float-little-64>>
      assert Tensor.decode(fp64_nf, :fp64, non_finite: :zero) == {:ok, [0.0, 2.5]}
      assert Tensor.decode(fp64_nf, :fp64, non_finite: :atoms) == {:ok, [:infinity, 2.5]}

      # FP32 / FP64 overflow rejected cleanly
      assert {:error, {:value_out_of_range, _}} = Tensor.encode([1.0e40], :fp32)
      assert {:error, {:value_out_of_range, _}} = Tensor.encode([Integer.pow(10, 400)], :fp64)

      assert {:ok, bin32} = Tensor.encode([0.25, -1.5, 42.125], :fp32)
      assert {:ok, [0.25, -1.5, 42.125]} = Tensor.decode(bin32, :fp32)

      assert {:ok, bin64} = Tensor.encode([0.125, -99.5], :fp64)
      assert {:ok, [0.125, -99.5]} = Tensor.decode(bin64, :fp64)
    end
  end

  describe "quantize/2, dequantize/3, and bounds/overflow guards" do
    test "handles asymmetric and symmetric affine quantization and clamping" do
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

      symm_spec = %TensorSpec{
        index: 0,
        name: "symm",
        dims: [3],
        data_format: :int8,
        quant_format: :affine_symmetric,
        scale: 0.015625,
        zero_point: 99,
        byte_size: 3
      }

      assert {:ok, symm_bin} = Tensor.quantize([-1.0, 0.0, 0.5], symm_spec)
      assert symm_bin == <<-64::signed-8, 0::signed-8, 32::signed-8>>
      assert Tensor.dequantize(symm_bin, symm_spec) == {:ok, [-1.0, 0.0, 0.5]}

      assert Tensor.quantize([1.0], data_format: :uint8, quant_format: :affine, scale: 0.0) ==
               {:error, :invalid_scale}
    end

    test "handles dynamic fixed-point (DFP), int64/uint64 quantization, and overflow guards" do
      spec_pos = %TensorSpec{
        index: 0,
        name: "dfp_pos",
        dims: [4],
        data_format: :int8,
        quant_format: :dfp,
        fixed_point_pos: 4,
        byte_size: 4
      }

      assert {:ok, bin} = Tensor.quantize([-10.0, 0.5, -1.25, 10.0], spec_pos)
      assert bin == <<-128::signed-8, 8::signed-8, -20::signed-8, 127::signed-8>>
      assert {:ok, [-8.0, 0.5, -1.25, 7.9375]} = Tensor.dequantize(bin, spec_pos)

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
      assert Tensor.dequantize(bin_neg, spec_neg) == {:ok, [-8.0, 0.0, 12.0]}

      # int64 / uint64 quantization bounds work
      assert {:ok, bin_i64} =
               Tensor.quantize([-5.0, 10.0], data_format: :int64, quant_format: :none)

      assert Tensor.dequantize(bin_i64, data_format: :int64, quant_format: :none) ==
               {:ok, [-5.0, 10.0]}

      assert {:ok, bin_u64} =
               Tensor.quantize([-5.0, 10.0], data_format: :uint64, quant_format: :none)

      assert Tensor.dequantize(bin_u64, data_format: :uint64, quant_format: :none) ==
               {:ok, [0.0, 10.0]}

      # Guard fp_pos outside -1022..1023
      assert Tensor.quantize([1.0], data_format: :int8, quant_format: :dfp, fixed_point_pos: 2000) ==
               {:error, :invalid_fixed_point_pos}

      assert Tensor.dequantize(<<1>>,
               data_format: :int8,
               quant_format: :dfp,
               fixed_point_pos: -2000
             ) ==
               {:error, :invalid_fixed_point_pos}

      # Guard numeric overflow in v / scale and v * factor (saturates cleanly without crash)
      assert {:ok, <<255, 0>>} =
               Tensor.quantize([1.0e300, -1.0e300],
                 data_format: :uint8,
                 quant_format: :affine,
                 scale: 1.0e-30
               )

      assert {:ok, <<127::signed-8, -128::signed-8>>} =
               Tensor.quantize([1.0e300, -1.0e300],
                 data_format: :int8,
                 quant_format: :dfp,
                 fixed_point_pos: 500
               )
    end

    test "rejects empty/zero-element dims and supports non_finite on dequantize/3" do
      bad_spec = %TensorSpec{
        index: 0,
        name: "bad",
        dims: [],
        data_format: :fp16,
        quant_format: :none,
        byte_size: 0
      }

      assert Tensor.quantize([], bad_spec) == {:error, :invalid_dims}
      assert Tensor.dequantize(<<>>, bad_spec) == {:error, :invalid_dims}
      assert Tensor.quantize([1.0], data_format: :uint8, dims: [0, 4]) == {:error, :invalid_dims}

      fp16_spec = %TensorSpec{
        index: 0,
        name: "x",
        dims: [2],
        data_format: :fp16,
        quant_format: :none,
        byte_size: 4
      }

      nf_bin = <<0x00, 0x3C, 0x01, 0x7E>>
      assert Tensor.dequantize(nf_bin, fp16_spec) == {:error, :non_finite_float}
      assert Tensor.dequantize(nf_bin, fp16_spec, non_finite: :zero) == {:ok, [1.0, 0.0]}
      assert Tensor.dequantize(nf_bin, fp16_spec, non_finite: :atoms) == {:ok, [1.0, :nan]}
    end
  end

  describe "quantize_binary/3 and dequantize_binary/3 zero-list fast paths" do
    test "exact parity with list quantize/2 and dequantize/2 across affine, dfp, fp16, bf16, and u8 inputs" do
      vals = [-10.0, -0.5, 0.0, 0.25, 0.75, 1.5, 12.0, 255.0]
      f32_bin = for v <- vals, into: <<>>, do: <<v::float-little-32>>

      specs = [
        %TensorSpec{
          index: 0,
          name: "aff_u8",
          dims: [8],
          data_format: :uint8,
          quant_format: :affine,
          scale: 0.05,
          zero_point: 128,
          byte_size: 8
        },
        %TensorSpec{
          index: 0,
          name: "symm_i8",
          dims: [8],
          data_format: :int8,
          quant_format: :affine_symmetric,
          scale: 0.125,
          zero_point: 0,
          byte_size: 8
        },
        %TensorSpec{
          index: 0,
          name: "dfp_i16",
          dims: [8],
          data_format: :int16,
          quant_format: :dfp,
          fixed_point_pos: 3,
          byte_size: 16
        },
        %TensorSpec{
          index: 0,
          name: "fp16",
          dims: [8],
          data_format: :fp16,
          quant_format: :none,
          byte_size: 16
        },
        %TensorSpec{
          index: 0,
          name: "bf16",
          dims: [8],
          data_format: :bf16,
          quant_format: :none,
          byte_size: 16
        },
        %TensorSpec{
          index: 0,
          name: "fp32",
          dims: [8],
          data_format: :fp32,
          quant_format: :none,
          byte_size: 32
        }
      ]

      for spec <- specs do
        {:ok, list_q} = Tensor.quantize(vals, spec)
        {:ok, bin_q} = Tensor.quantize_binary(f32_bin, spec)
        assert bin_q == list_q, "quantize_binary mismatch for #{spec.name}"

        {:ok, list_deq} = Tensor.dequantize(bin_q, spec)
        {:ok, bin_deq} = Tensor.dequantize_binary(bin_q, spec)
        assert byte_size(bin_deq) == length(vals) * 4

        decoded_f32 = for <<f::float-little-32 <- bin_deq>>, do: f

        for {a, b} <- Enum.zip(list_deq, decoded_f32) do
          assert_in_delta a, b, 1.0e-5
        end
      end

      # :u8 input_format fast path (e.g., raw image bytes)
      u8_pixels = <<0, 64, 128, 255>>

      u8_spec = %TensorSpec{
        index: 0,
        name: "img",
        dims: [4],
        data_format: :int8,
        quant_format: :affine,
        scale: 2.0,
        zero_point: -128,
        byte_size: 4
      }

      assert {:ok, expected_u8_q} = Tensor.quantize([0, 64, 128, 255], u8_spec)
      assert {:ok, ^expected_u8_q} = Tensor.quantize_binary(u8_pixels, u8_spec, input_format: :u8)

      # Identity pass-through for u8 -> uint8 :none
      id_spec = %{u8_spec | data_format: :uint8, quant_format: :none}
      assert {:ok, ^u8_pixels} = Tensor.quantize_binary(u8_pixels, id_spec, input_format: :u8)
    end

    test "detects non-finite floats in quantize_binary and handles non_finite in dequantize_binary" do
      spec = %TensorSpec{
        index: 0,
        name: "x",
        dims: [2],
        data_format: :fp16,
        quant_format: :none,
        byte_size: 4
      }

      f32_with_nan = <<1.0::float-little-32, 0, 0, 0xC0, 0x7F>>
      assert Tensor.quantize_binary(f32_with_nan, spec) == {:error, :non_finite_float}

      fp16_with_nan = <<0x00, 0x3C, 0x01, 0x7E>>
      assert Tensor.dequantize_binary(fp16_with_nan, spec) == {:error, :non_finite_float}

      assert Tensor.dequantize_binary(fp16_with_nan, spec, non_finite: :zero) ==
               {:ok, <<1.0::float-little-32, 0.0::float-little-32>>}

      assert Tensor.dequantize_binary(fp16_with_nan, spec, non_finite: :atoms) ==
               {:error, :invalid_option}
    end
  end
end
