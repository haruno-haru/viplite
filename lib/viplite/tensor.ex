defmodule Viplite.Tensor do
  @moduledoc """
  Pure-Elixir tensor encoding, decoding, shape sizing, and quantization helpers.

  Matches VeriSilicon VIPLite `vip_buffer_format_e` and `vip_buffer_quantize_format_e`
  semantics, including IEEE-754 half-precision (`:fp16`), `:bf16`, dynamic fixed-point
  (`:dfp`), and asymmetric affine (`:affine`) quantization.
  """

  import Bitwise

  alias Viplite.TensorSpec

  @type data_format ::
          :fp32
          | :fp16
          | :uint8
          | :int8
          | :uint16
          | :int16
          | :bf16
          | :int32
          | :uint32
          | :int64
          | :uint64
          | :fp64
          | :int4
          | :uint4
          | :bool8
          | {:unknown, non_neg_integer()}

  @type quant_format ::
          :none
          | :dfp
          | :affine
          | :affine_symmetric
          | {:unknown, non_neg_integer()}

  @doc """
  Decodes a VIPLite `vip_buffer_format_e` integer code into a format atom.
  """
  @spec data_format_from_code(non_neg_integer()) :: data_format()
  def data_format_from_code(0), do: :fp32
  def data_format_from_code(1), do: :fp16
  def data_format_from_code(2), do: :uint8
  def data_format_from_code(3), do: :int8
  def data_format_from_code(4), do: :uint16
  def data_format_from_code(5), do: :int16
  def data_format_from_code(7), do: :bf16
  def data_format_from_code(8), do: :int32
  def data_format_from_code(9), do: :uint32
  def data_format_from_code(10), do: :int64
  def data_format_from_code(11), do: :uint64
  def data_format_from_code(12), do: :fp64
  def data_format_from_code(13), do: :int4
  def data_format_from_code(14), do: :uint4
  def data_format_from_code(16), do: :bool8
  def data_format_from_code(code) when is_integer(code) and code >= 0, do: {:unknown, code}

  @doc """
  Encodes a format atom into its VIPLite `vip_buffer_format_e` integer code.
  """
  @spec data_format_to_code(data_format()) ::
          {:ok, non_neg_integer()} | {:error, :unsupported_format}
  def data_format_to_code(:fp32), do: {:ok, 0}
  def data_format_to_code(:fp16), do: {:ok, 1}
  def data_format_to_code(:uint8), do: {:ok, 2}
  def data_format_to_code(:int8), do: {:ok, 3}
  def data_format_to_code(:uint16), do: {:ok, 4}
  def data_format_to_code(:int16), do: {:ok, 5}
  def data_format_to_code(:bf16), do: {:ok, 7}
  def data_format_to_code(:int32), do: {:ok, 8}
  def data_format_to_code(:uint32), do: {:ok, 9}
  def data_format_to_code(:int64), do: {:ok, 10}
  def data_format_to_code(:uint64), do: {:ok, 11}
  def data_format_to_code(:fp64), do: {:ok, 12}
  def data_format_to_code(:int4), do: {:ok, 13}
  def data_format_to_code(:uint4), do: {:ok, 14}
  def data_format_to_code(:bool8), do: {:ok, 16}
  def data_format_to_code({:unknown, code}) when is_integer(code) and code >= 0, do: {:ok, code}
  def data_format_to_code(_), do: {:error, :unsupported_format}

  @doc """
  Decodes a VIPLite `vip_buffer_quantize_format_e` integer code into a quantization atom.
  """
  @spec quant_format_from_code(non_neg_integer()) :: quant_format()
  def quant_format_from_code(0), do: :none
  def quant_format_from_code(1), do: :dfp
  def quant_format_from_code(2), do: :affine
  def quant_format_from_code(3), do: :affine_symmetric
  def quant_format_from_code(code) when is_integer(code) and code >= 0, do: {:unknown, code}

  @doc """
  Encodes a quantization atom into its VIPLite `vip_buffer_quantize_format_e` integer code.
  """
  @spec quant_format_to_code(quant_format()) ::
          {:ok, non_neg_integer()} | {:error, :unsupported_quant_format}
  def quant_format_to_code(:none), do: {:ok, 0}
  def quant_format_to_code(:dfp), do: {:ok, 1}
  def quant_format_to_code(:affine), do: {:ok, 2}
  def quant_format_to_code(:affine_symmetric), do: {:ok, 3}
  def quant_format_to_code({:unknown, code}) when is_integer(code) and code >= 0, do: {:ok, code}
  def quant_format_to_code(_), do: {:error, :unsupported_quant_format}

  @doc """
  Returns the bit width of a single element for `data_format`.
  """
  @spec bits_per_element(data_format()) :: {:ok, pos_integer()} | {:error, :unsupported_format}
  def bits_per_element(:int4), do: {:ok, 4}
  def bits_per_element(:uint4), do: {:ok, 4}
  def bits_per_element(:uint8), do: {:ok, 8}
  def bits_per_element(:int8), do: {:ok, 8}
  def bits_per_element(:bool8), do: {:ok, 8}
  def bits_per_element(:fp16), do: {:ok, 16}
  def bits_per_element(:bf16), do: {:ok, 16}
  def bits_per_element(:uint16), do: {:ok, 16}
  def bits_per_element(:int16), do: {:ok, 16}
  def bits_per_element(:fp32), do: {:ok, 32}
  def bits_per_element(:int32), do: {:ok, 32}
  def bits_per_element(:uint32), do: {:ok, 32}
  def bits_per_element(:int64), do: {:ok, 64}
  def bits_per_element(:uint64), do: {:ok, 64}
  def bits_per_element(:fp64), do: {:ok, 64}
  def bits_per_element(_), do: {:error, :unsupported_format}

  @doc """
  Returns the byte width of a single element for byte-aligned formats.
  """
  @spec bytes_per_element(data_format()) :: {:ok, pos_integer()} | {:error, :unsupported_format}
  def bytes_per_element(format) do
    case bits_per_element(format) do
      {:ok, bits} when rem(bits, 8) == 0 -> {:ok, div(bits, 8)}
      _ -> {:error, :unsupported_format}
    end
  end

  @doc """
  Returns the total number of elements for a dimension list.
  """
  @spec element_count([non_neg_integer()]) :: non_neg_integer()
  def element_count([]), do: 0

  def element_count(dims) when is_list(dims) do
    Enum.reduce(dims, 1, fn dim, acc -> acc * dim end)
  end

  @doc """
  Computes the exact logical byte size using VIPLite's dimension-0 bit-packing rule.
  """
  @spec byte_size([non_neg_integer()], data_format()) ::
          {:ok, non_neg_integer()} | {:error, :invalid_dims | :unsupported_format}
  def byte_size([], _format), do: {:error, :invalid_dims}

  def byte_size([dim0 | rest], format) when is_integer(dim0) and dim0 >= 0 do
    if Enum.all?(rest, &(is_integer(&1) and &1 >= 0)) do
      with {:ok, bits} <- bits_per_element(format) do
        row_bytes = (bits * dim0 + 7) >>> 3
        total = Enum.reduce(rest, row_bytes, fn dim, acc -> acc * dim end)
        {:ok, total}
      end
    else
      {:error, :invalid_dims}
    end
  end

  def byte_size(_dims, _format), do: {:error, :invalid_dims}

  @doc """
  Validates that `binary` has the exact byte size expected by `spec` or `{dims, data_format}`.
  """
  @spec validate_binary(binary(), TensorSpec.t() | {[non_neg_integer()], data_format()}) ::
          :ok | {:error, term()}
  def validate_binary(binary, %TensorSpec{byte_size: expected}) when is_binary(binary) do
    actual = Kernel.byte_size(binary)

    if actual == expected do
      :ok
    else
      {:error, {:byte_size_mismatch, expected: expected, actual: actual}}
    end
  end

  def validate_binary(binary, {dims, format}) when is_binary(binary) do
    with {:ok, expected} <- __MODULE__.byte_size(dims, format) do
      actual = Kernel.byte_size(binary)

      if actual == expected do
        :ok
      else
        {:error, {:byte_size_mismatch, expected: expected, actual: actual}}
      end
    end
  end

  @doc """
  Encodes a list of numbers into a little-endian raw tensor binary for `data_format`.
  """
  @spec encode([number()], data_format()) :: {:ok, binary()} | {:error, term()}
  def encode(values, format) when is_list(values) do
    case format do
      :uint8 ->
        encode_integers(values, 0, 255, fn v -> <<v::unsigned-8>> end)

      :int8 ->
        encode_integers(values, -128, 127, fn v -> <<v::signed-8>> end)

      :bool8 ->
        encode_bools(values)

      :uint16 ->
        encode_integers(values, 0, 65_535, fn v -> <<v::unsigned-little-16>> end)

      :int16 ->
        encode_integers(values, -32_768, 32_767, fn v -> <<v::signed-little-16>> end)

      :int32 ->
        encode_integers(values, -2_147_483_648, 2_147_483_647, fn v -> <<v::signed-little-32>> end)

      :uint32 ->
        encode_integers(values, 0, 4_294_967_295, fn v -> <<v::unsigned-little-32>> end)

      :int64 ->
        encode_integers(values, -9_223_372_036_854_775_808, 9_223_372_036_854_775_807, fn v ->
          <<v::signed-little-64>>
        end)

      :uint64 ->
        encode_integers(values, 0, 18_446_744_073_709_551_615, fn v ->
          <<v::unsigned-little-64>>
        end)

      :fp16 ->
        encode_fp16_list(values)

      :bf16 ->
        encode_bf16_list(values)

      :fp32 ->
        encode_floats(values, fn v -> <<v::float-little-32>> end)

      :fp64 ->
        encode_floats(values, fn v -> <<v::float-little-64>> end)

      _ ->
        {:error, :unsupported_format}
    end
  end

  @doc """
  Decodes a little-endian raw tensor binary into a list of Elixir numbers.
  """
  @spec decode(binary(), data_format()) :: {:ok, [number()]} | {:error, term()}
  def decode(binary, format) when is_binary(binary) do
    with {:ok, width} <- bytes_per_element(format),
         :ok <- check_alignment(binary, width) do
      do_decode(binary, format)
    end
  end

  @doc """
  Quantizes and encodes a list of floating-point values according to a `%Viplite.TensorSpec{}`
  or quantization options (`:data_format`, `:quant_format`, `:fixed_point_pos`, `:scale`, `:zero_point`, `:dims`).
  """
  @spec quantize([number()], TensorSpec.t() | keyword() | map()) ::
          {:ok, binary()} | {:error, term()}
  def quantize(values, %TensorSpec{} = spec) when is_list(values) do
    expected_count = TensorSpec.element_count(spec)
    actual_count = length(values)

    if expected_count > 0 and actual_count != expected_count do
      {:error, {:element_count_mismatch, expected: expected_count, actual: actual_count}}
    else
      do_quantize(
        values,
        spec.data_format,
        spec.quant_format,
        spec.fixed_point_pos,
        spec.scale,
        spec.zero_point
      )
    end
  end

  def quantize(values, opts) when is_list(values) and (is_list(opts) or is_map(opts)) do
    data_format = fetch_opt(opts, :data_format, nil)
    quant_format = fetch_opt(opts, :quant_format, :none)
    fp_pos = fetch_opt(opts, :fixed_point_pos, 0)
    scale = fetch_opt(opts, :scale, 1.0)
    zero_point = fetch_opt(opts, :zero_point, 0)
    dims = fetch_opt(opts, :dims, nil)

    cond do
      is_nil(data_format) ->
        {:error, :missing_data_format}

      is_list(dims) and element_count(dims) != length(values) ->
        {:error, {:element_count_mismatch, expected: element_count(dims), actual: length(values)}}

      true ->
        do_quantize(values, data_format, quant_format, fp_pos, scale, zero_point)
    end
  end

  @doc """
  Decodes and dequantizes a raw tensor binary into floating-point values according to a
  `%Viplite.TensorSpec{}` or quantization options.
  """
  @spec dequantize(binary(), TensorSpec.t() | keyword() | map()) ::
          {:ok, [float()]} | {:error, term()}
  def dequantize(binary, %TensorSpec{} = spec) when is_binary(binary) do
    with :ok <- validate_binary(binary, spec) do
      do_dequantize(
        binary,
        spec.data_format,
        spec.quant_format,
        spec.fixed_point_pos,
        spec.scale,
        spec.zero_point
      )
    end
  end

  def dequantize(binary, opts) when is_binary(binary) and (is_list(opts) or is_map(opts)) do
    data_format = fetch_opt(opts, :data_format, nil)
    quant_format = fetch_opt(opts, :quant_format, :none)
    fp_pos = fetch_opt(opts, :fixed_point_pos, 0)
    scale = fetch_opt(opts, :scale, 1.0)
    zero_point = fetch_opt(opts, :zero_point, 0)
    dims = fetch_opt(opts, :dims, nil)

    cond do
      is_nil(data_format) ->
        {:error, :missing_data_format}

      is_list(dims) ->
        with :ok <- validate_binary(binary, {dims, data_format}) do
          do_dequantize(binary, data_format, quant_format, fp_pos, scale, zero_point)
        end

      true ->
        do_dequantize(binary, data_format, quant_format, fp_pos, scale, zero_point)
    end
  end

  @doc """
  Encodes a single finite float into an IEEE-754 binary16 little-endian 2-byte binary.
  """
  @spec encode_fp16(number()) :: binary()
  def encode_fp16(value) when is_number(value) do
    <<u32::unsigned-little-32>> = <<value * 1.0::float-little-32>>
    sign = u32 >>> 31 &&& 1
    exp32 = u32 >>> 23 &&& 0xFF
    frac32 = u32 &&& 0x7FFFFF

    u16 =
      cond do
        exp32 == 0 ->
          sign <<< 15

        exp32 == 0xFF ->
          # Overflow from float64 -> float32 (or Inf/NaN)
          sign <<< 15 ||| 0x7C00

        true ->
          unbiased = exp32 - 127

          cond do
            unbiased > 15 ->
              # Overflow in binary16 -> infinity
              sign <<< 15 ||| 0x7C00

            unbiased < -24 ->
              # Underflow to signed zero
              sign <<< 15

            unbiased < -14 ->
              # Subnormal binary16 with round-to-nearest-even
              shift = -14 - unbiased
              sig = 0x800000 ||| frac32
              shifted_shift = shift + 13
              half = 1 <<< (shifted_shift - 1)
              mask = (1 <<< shifted_shift) - 1
              rem_bits = sig &&& mask
              mant = sig >>> shifted_shift

              rounded =
                if rem_bits > half or (rem_bits == half and (mant &&& 1) == 1) do
                  mant + 1
                else
                  mant
                end

              sign <<< 15 ||| rounded

            true ->
              # Normal binary16 with round-to-nearest-even
              exp16 = unbiased + 15
              mant = frac32 >>> 13
              rem_bits = frac32 &&& 0x1FFF

              {exp16, mant} =
                if rem_bits > 0x1000 or (rem_bits == 0x1000 and (mant &&& 1) == 1) do
                  next_mant = mant + 1

                  if next_mant == 0x400 do
                    {exp16 + 1, 0}
                  else
                    {exp16, next_mant}
                  end
                else
                  {exp16, mant}
                end

              if exp16 >= 31 do
                sign <<< 15 ||| 0x7C00
              else
                sign <<< 15 ||| exp16 <<< 10 ||| mant
              end
          end
      end

    <<u16::unsigned-little-16>>
  end

  @doc """
  Decodes a single IEEE-754 binary16 little-endian 2-byte binary into an Elixir float.
  """
  @spec decode_fp16(binary()) :: {:ok, float()} | {:error, :invalid_binary | :non_finite_float}
  def decode_fp16(<<u16::unsigned-little-16>>) do
    sign = u16 >>> 15 &&& 1
    exp16 = u16 >>> 10 &&& 0x1F
    frac16 = u16 &&& 0x3FF

    case exp16 do
      0 ->
        if frac16 == 0 do
          {:ok, if(sign == 1, do: -0.0, else: 0.0)}
        else
          val = frac16 * :math.pow(2.0, -24)
          {:ok, if(sign == 1, do: -val, else: val)}
        end

      31 ->
        {:error, :non_finite_float}

      _ ->
        exp32 = exp16 + 112
        u32 = sign <<< 31 ||| exp32 <<< 23 ||| frac16 <<< 13
        <<val::float-little-32>> = <<u32::unsigned-little-32>>
        {:ok, val}
    end
  end

  def decode_fp16(_), do: {:error, :invalid_binary}

  @doc """
  Encodes a single finite float into a bfloat16 little-endian 2-byte binary.
  """
  @spec encode_bf16(number()) :: binary()
  def encode_bf16(value) when is_number(value) do
    <<u32::unsigned-little-32>> = <<value * 1.0::float-little-32>>
    bias = 0x7FFF + (u32 >>> 16 &&& 1)
    u16 = (u32 + bias) >>> 16 &&& 0xFFFF
    <<u16::unsigned-little-16>>
  end

  @doc """
  Decodes a single bfloat16 little-endian 2-byte binary into an Elixir float.
  """
  @spec decode_bf16(binary()) :: {:ok, float()} | {:error, :invalid_binary | :non_finite_float}
  def decode_bf16(<<u16::unsigned-little-16>>) do
    exp = u16 >>> 7 &&& 0xFF

    if exp == 0xFF do
      {:error, :non_finite_float}
    else
      u32 = u16 <<< 16
      <<val::float-little-32>> = <<u32::unsigned-little-32>>
      {:ok, val}
    end
  end

  def decode_bf16(_), do: {:error, :invalid_binary}

  # Internal quantization & codec helpers

  defp do_quantize(values, data_format, :none, _fp_pos, _scale, _zp) do
    if float_format?(data_format) do
      encode(values, data_format)
    else
      with {:ok, {min_v, max_v}} <- integer_bounds(data_format) do
        clamped = Enum.map(values, fn v -> clamp_round(v, min_v, max_v) end)
        encode(clamped, data_format)
      end
    end
  end

  defp do_quantize(values, data_format, :dfp, fp_pos, _scale, _zp) when is_integer(fp_pos) do
    with {:ok, {min_v, max_v}} <- integer_bounds(data_format) do
      factor = :math.pow(2.0, fp_pos)
      quantized = Enum.map(values, fn v -> clamp_round(v * factor, min_v, max_v) end)
      encode(quantized, data_format)
    end
  end

  defp do_quantize(values, data_format, quant, _fp_pos, scale, zero_point)
       when quant in [:affine, :affine_symmetric] and is_number(scale) and is_integer(zero_point) do
    if scale == 0 or scale == 0.0 do
      {:error, :invalid_scale}
    else
      with {:ok, {min_v, max_v}} <- integer_bounds(data_format) do
        zp = if quant == :affine_symmetric, do: 0, else: zero_point
        quantized = Enum.map(values, fn v -> clamp_round(v / scale + zp, min_v, max_v) end)
        encode(quantized, data_format)
      end
    end
  end

  defp do_quantize(_values, _data_format, _quant, _fp_pos, _scale, _zp),
    do: {:error, :unsupported_quant_format}

  defp do_dequantize(binary, data_format, :none, _fp_pos, _scale, _zp) do
    with {:ok, values} <- decode(binary, data_format) do
      {:ok, Enum.map(values, &(&1 * 1.0))}
    end
  end

  defp do_dequantize(binary, data_format, :dfp, fp_pos, _scale, _zp) when is_integer(fp_pos) do
    with {:ok, values} <- decode(binary, data_format) do
      inv = :math.pow(2.0, -fp_pos)
      {:ok, Enum.map(values, &(&1 * inv))}
    end
  end

  defp do_dequantize(binary, data_format, quant, _fp_pos, scale, zero_point)
       when quant in [:affine, :affine_symmetric] and is_number(scale) and is_integer(zero_point) do
    with {:ok, values} <- decode(binary, data_format) do
      zp = if quant == :affine_symmetric, do: 0, else: zero_point
      {:ok, Enum.map(values, &((&1 - zp) * scale))}
    end
  end

  defp do_dequantize(_binary, _data_format, _quant, _fp_pos, _scale, _zp),
    do: {:error, :unsupported_quant_format}

  defp float_format?(f), do: f in [:fp16, :bf16, :fp32, :fp64]

  defp integer_bounds(:uint8), do: {:ok, {0, 255}}
  defp integer_bounds(:int8), do: {:ok, {-128, 127}}
  defp integer_bounds(:bool8), do: {:ok, {0, 1}}
  defp integer_bounds(:uint16), do: {:ok, {0, 65_535}}
  defp integer_bounds(:int16), do: {:ok, {-32_768, 32_767}}
  defp integer_bounds(:int32), do: {:ok, {-2_147_483_648, 2_147_483_647}}
  defp integer_bounds(:uint32), do: {:ok, {0, 4_294_967_295}}
  defp integer_bounds(_), do: {:error, :unsupported_format}

  defp clamp_round(value, min_v, max_v) do
    value
    |> round()
    |> max(min_v)
    |> min(max_v)
  end

  defp check_alignment(binary, width) do
    if rem(Kernel.byte_size(binary), width) == 0 do
      :ok
    else
      {:error, :unaligned_binary}
    end
  end

  defp encode_integers(values, min_v, max_v, pack_fn) do
    Enum.reduce_while(values, {:ok, []}, fn
      v, {:ok, acc} when is_integer(v) and v >= min_v and v <= max_v ->
        {:cont, {:ok, [pack_fn.(v) | acc]}}

      v, _ ->
        {:halt, {:error, {:value_out_of_range, v}}}
    end)
    |> case do
      {:ok, chunks} -> {:ok, chunks |> Enum.reverse() |> IO.iodata_to_binary()}
      error -> error
    end
  end

  defp encode_bools(values) do
    Enum.reduce_while(values, {:ok, []}, fn
      v, {:ok, acc} when v in [0, 1, false, true] ->
        byte = if v in [1, true], do: 1, else: 0
        {:cont, {:ok, [<<byte::unsigned-8>> | acc]}}

      v, _ ->
        {:halt, {:error, {:value_out_of_range, v}}}
    end)
    |> case do
      {:ok, chunks} -> {:ok, chunks |> Enum.reverse() |> IO.iodata_to_binary()}
      error -> error
    end
  end

  defp encode_floats(values, pack_fn) do
    Enum.reduce_while(values, {:ok, []}, fn
      v, {:ok, acc} when is_number(v) ->
        {:cont, {:ok, [pack_fn.(v * 1.0) | acc]}}

      v, _ ->
        {:halt, {:error, {:invalid_number, v}}}
    end)
    |> case do
      {:ok, chunks} -> {:ok, chunks |> Enum.reverse() |> IO.iodata_to_binary()}
      error -> error
    end
  end

  defp encode_fp16_list(values) do
    Enum.reduce_while(values, {:ok, []}, fn
      v, {:ok, acc} when is_number(v) ->
        {:cont, {:ok, [encode_fp16(v) | acc]}}

      v, _ ->
        {:halt, {:error, {:invalid_number, v}}}
    end)
    |> case do
      {:ok, chunks} -> {:ok, chunks |> Enum.reverse() |> IO.iodata_to_binary()}
      error -> error
    end
  end

  defp encode_bf16_list(values) do
    Enum.reduce_while(values, {:ok, []}, fn
      v, {:ok, acc} when is_number(v) ->
        {:cont, {:ok, [encode_bf16(v) | acc]}}

      v, _ ->
        {:halt, {:error, {:invalid_number, v}}}
    end)
    |> case do
      {:ok, chunks} -> {:ok, chunks |> Enum.reverse() |> IO.iodata_to_binary()}
      error -> error
    end
  end

  defp do_decode(bin, :uint8), do: {:ok, for(<<v::unsigned-8 <- bin>>, do: v)}
  defp do_decode(bin, :int8), do: {:ok, for(<<v::signed-8 <- bin>>, do: v)}
  defp do_decode(bin, :bool8), do: {:ok, for(<<v::unsigned-8 <- bin>>, do: v)}
  defp do_decode(bin, :uint16), do: {:ok, for(<<v::unsigned-little-16 <- bin>>, do: v)}
  defp do_decode(bin, :int16), do: {:ok, for(<<v::signed-little-16 <- bin>>, do: v)}
  defp do_decode(bin, :int32), do: {:ok, for(<<v::signed-little-32 <- bin>>, do: v)}
  defp do_decode(bin, :uint32), do: {:ok, for(<<v::unsigned-little-32 <- bin>>, do: v)}
  defp do_decode(bin, :int64), do: {:ok, for(<<v::signed-little-64 <- bin>>, do: v)}
  defp do_decode(bin, :uint64), do: {:ok, for(<<v::unsigned-little-64 <- bin>>, do: v)}

  defp do_decode(bin, :fp16), do: decode_fp16_chunks(bin, [])
  defp do_decode(bin, :bf16), do: decode_bf16_chunks(bin, [])
  defp do_decode(bin, :fp32), do: decode_fp32_chunks(bin, [])
  defp do_decode(bin, :fp64), do: decode_fp64_chunks(bin, [])

  defp decode_fp16_chunks(<<>>, acc), do: {:ok, Enum.reverse(acc)}

  defp decode_fp16_chunks(<<chunk::binary-2, rest::binary>>, acc) do
    case decode_fp16(chunk) do
      {:ok, val} -> decode_fp16_chunks(rest, [val | acc])
      error -> error
    end
  end

  defp decode_bf16_chunks(<<>>, acc), do: {:ok, Enum.reverse(acc)}

  defp decode_bf16_chunks(<<chunk::binary-2, rest::binary>>, acc) do
    case decode_bf16(chunk) do
      {:ok, val} -> decode_bf16_chunks(rest, [val | acc])
      error -> error
    end
  end

  defp decode_fp32_chunks(<<>>, acc), do: {:ok, Enum.reverse(acc)}

  defp decode_fp32_chunks(<<val::float-little-32, rest::binary>>, acc) do
    decode_fp32_chunks(rest, [val | acc])
  end

  defp decode_fp32_chunks(<<_::binary-4, _rest::binary>>, _acc), do: {:error, :non_finite_float}

  defp decode_fp64_chunks(<<>>, acc), do: {:ok, Enum.reverse(acc)}

  defp decode_fp64_chunks(<<val::float-little-64, rest::binary>>, acc) do
    decode_fp64_chunks(rest, [val | acc])
  end

  defp decode_fp64_chunks(<<_::binary-8, _rest::binary>>, _acc), do: {:error, :non_finite_float}

  defp fetch_opt(opts, key, default) when is_list(opts), do: Keyword.get(opts, key, default)
  defp fetch_opt(opts, key, default) when is_map(opts), do: Map.get(opts, key, default)
end
