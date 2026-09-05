defmodule Viplite.Tensor do
  @moduledoc """
  Pure-Elixir tensor encoding, decoding, shape sizing, and quantization helpers.

  Matches VeriSilicon VIPLite `vip_buffer_format_e` and `vip_buffer_quantize_format_e`
  semantics, including IEEE-754 half-precision (`:fp16`), `:bf16`, dynamic fixed-point
  (`:dfp`), asymmetric affine (`:affine`), and symmetric affine (`:affine_symmetric`)
  quantization.

  For high-throughput pipelines (such as camera frames or `Nx` tensors), prefer
  `quantize_binary/3` and `dequantize_binary/3`, which operate directly on packed binaries
  using binary comprehensions with zero intermediate Elixir lists.
  """

  import Bitwise

  alias Viplite.TensorSpec

  @fp16_overflow 65_520.0
  @bf16_overflow 3.3961513572656097e38
  @fp32_max 3.4028234663852886e38
  @fp64_max 1.7976931348623157e308
  @fp_pos_min -1022
  @fp_pos_max 1023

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

  @type non_finite_mode :: :error | :zero | :atoms
  @type non_finite_atom :: :nan | :infinity | :neg_infinity
  @type decoded_number :: number() | non_finite_atom()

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
    if Enum.all?(dims, &(is_integer(&1) and &1 >= 0)) do
      Enum.reduce(dims, 1, fn dim, acc -> acc * dim end)
    else
      0
    end
  end

  @doc """
  Computes the exact logical byte size using VIPLite's dimension-0 bit-packing rule.

  Rejects empty or zero-element dimensions with `{:error, :invalid_dims}`.
  """
  @spec byte_size([pos_integer()], data_format()) ::
          {:ok, pos_integer()} | {:error, :invalid_dims | :unsupported_format}
  def byte_size([], _format), do: {:error, :invalid_dims}

  def byte_size([dim0 | rest], format) when is_integer(dim0) and dim0 > 0 do
    if Enum.all?(rest, &(is_integer(&1) and &1 > 0)) do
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
  @spec validate_binary(binary(), TensorSpec.t() | {[pos_integer()], data_format()}) ::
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
  @spec encode([number() | boolean()], data_format()) :: {:ok, binary()} | {:error, term()}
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
        encode_floats(values, @fp32_max, fn v -> <<v::float-little-32>> end)

      :fp64 ->
        encode_floats(values, @fp64_max, fn v -> <<v::float-little-64>> end)

      _ ->
        {:error, :unsupported_format}
    end
  end

  @doc """
  Decodes a little-endian raw tensor binary into a list of Elixir numbers.

  ## Options

    * `:non_finite` - How to handle IEEE-754 `NaN`, `+Inf`, and `-Inf` values:
      * `:error` (default) - Returns `{:error, :non_finite_float}`.
      * `:zero` - Replaces non-finite elements with `0.0`.
      * `:atoms` - Decodes non-finite elements as `:nan`, `:infinity`, or `:neg_infinity`.
  """
  @spec decode(binary(), data_format(), keyword()) ::
          {:ok, [decoded_number()]} | {:error, term()}
  def decode(binary, format, opts \\ []) when is_binary(binary) and is_list(opts) do
    with {:ok, non_finite} <- parse_non_finite_opt(opts, [:error, :zero, :atoms]),
         {:ok, width} <- bytes_per_element(format),
         :ok <- check_alignment(binary, width) do
      do_decode(binary, format, non_finite)
    end
  end

  @doc """
  Quantizes and encodes a list of numbers according to a `%Viplite.TensorSpec{}`
  or quantization options (`:data_format`, `:quant_format`, `:fixed_point_pos`, `:scale`,
  `:zero_point`, `:dims`).
  """
  @spec quantize([number()], TensorSpec.t() | keyword() | map()) ::
          {:ok, binary()} | {:error, term()}
  def quantize(values, %TensorSpec{} = spec) when is_list(values) do
    with {:ok, expected_count} <- validate_positive_dims(spec.dims) do
      actual_count = length(values)

      if actual_count != expected_count do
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

      not is_nil(dims) ->
        with {:ok, expected_count} <- validate_positive_dims(dims) do
          actual_count = length(values)

          if actual_count != expected_count do
            {:error, {:element_count_mismatch, expected: expected_count, actual: actual_count}}
          else
            do_quantize(values, data_format, quant_format, fp_pos, scale, zero_point)
          end
        end

      true ->
        do_quantize(values, data_format, quant_format, fp_pos, scale, zero_point)
    end
  end

  @doc """
  Quantizes a packed little-endian `:f32` (default) or `:u8` binary directly into the target
  tensor binary format using binary comprehensions with zero intermediate Elixir lists.

  ## Options

    * `:input_format` - Source binary element format: `:f32` (default, alias `:fp32`) or
      `:u8` (alias `:uint8`).
  """
  @spec quantize_binary(binary(), TensorSpec.t() | keyword() | map(), keyword()) ::
          {:ok, binary()} | {:error, term()}
  def quantize_binary(binary, spec_or_opts, opts \\ [])

  def quantize_binary(binary, %TensorSpec{} = spec, opts)
      when is_binary(binary) and is_list(opts) do
    with {:ok, input_format} <- parse_input_format_opt(opts),
         {:ok, expected_count} <- validate_positive_dims(spec.dims),
         {:ok, in_width} <- input_format_width(input_format),
         :ok <- check_alignment(binary, in_width) do
      actual_count = div(Kernel.byte_size(binary), in_width)

      if actual_count != expected_count do
        {:error, {:element_count_mismatch, expected: expected_count, actual: actual_count}}
      else
        do_quantize_binary(
          binary,
          input_format,
          actual_count,
          spec.data_format,
          spec.quant_format,
          spec.fixed_point_pos,
          spec.scale,
          spec.zero_point
        )
      end
    end
  end

  def quantize_binary(binary, spec_opts, opts)
      when is_binary(binary) and (is_list(spec_opts) or is_map(spec_opts)) and is_list(opts) do
    data_format = fetch_opt(spec_opts, :data_format, nil)
    quant_format = fetch_opt(spec_opts, :quant_format, :none)
    fp_pos = fetch_opt(spec_opts, :fixed_point_pos, 0)
    scale = fetch_opt(spec_opts, :scale, 1.0)
    zero_point = fetch_opt(spec_opts, :zero_point, 0)
    dims = fetch_opt(spec_opts, :dims, nil)

    in_fmt_raw =
      case Keyword.fetch(opts, :input_format) do
        {:ok, v} -> v
        :error -> fetch_opt(spec_opts, :input_format, :f32)
      end

    with {:ok, input_format} <- normalize_input_format(in_fmt_raw),
         {:ok, in_width} <- input_format_width(input_format),
         :ok <- check_alignment(binary, in_width) do
      actual_count = div(Kernel.byte_size(binary), in_width)

      cond do
        is_nil(data_format) ->
          {:error, :missing_data_format}

        not is_nil(dims) ->
          with {:ok, expected_count} <- validate_positive_dims(dims) do
            if actual_count != expected_count do
              {:error, {:element_count_mismatch, expected: expected_count, actual: actual_count}}
            else
              do_quantize_binary(
                binary,
                input_format,
                actual_count,
                data_format,
                quant_format,
                fp_pos,
                scale,
                zero_point
              )
            end
          end

        true ->
          do_quantize_binary(
            binary,
            input_format,
            actual_count,
            data_format,
            quant_format,
            fp_pos,
            scale,
            zero_point
          )
      end
    end
  end

  @doc """
  Decodes and dequantizes a raw tensor binary into a list of floating-point values according
  to a `%Viplite.TensorSpec{}` or quantization options.

  ## Options

    * `:non_finite` - Handling for `NaN`/`Inf` values (`:error`, `:zero`, or `:atoms`).
  """
  @spec dequantize(binary(), TensorSpec.t() | keyword() | map(), keyword()) ::
          {:ok, [float() | non_finite_atom()]} | {:error, term()}
  def dequantize(binary, spec_or_opts, opts \\ [])

  def dequantize(binary, %TensorSpec{} = spec, opts) when is_binary(binary) and is_list(opts) do
    with {:ok, _count} <- validate_positive_dims(spec.dims),
         {:ok, non_finite} <- parse_non_finite_opt(opts, [:error, :zero, :atoms]),
         :ok <- validate_binary(binary, spec) do
      do_dequantize(
        binary,
        spec.data_format,
        spec.quant_format,
        spec.fixed_point_pos,
        spec.scale,
        spec.zero_point,
        non_finite
      )
    end
  end

  def dequantize(binary, spec_opts, opts)
      when is_binary(binary) and (is_list(spec_opts) or is_map(spec_opts)) and is_list(opts) do
    data_format = fetch_opt(spec_opts, :data_format, nil)
    quant_format = fetch_opt(spec_opts, :quant_format, :none)
    fp_pos = fetch_opt(spec_opts, :fixed_point_pos, 0)
    scale = fetch_opt(spec_opts, :scale, 1.0)
    zero_point = fetch_opt(spec_opts, :zero_point, 0)
    dims = fetch_opt(spec_opts, :dims, nil)

    non_finite_raw =
      case Keyword.fetch(opts, :non_finite) do
        {:ok, v} -> v
        :error -> fetch_opt(spec_opts, :non_finite, :error)
      end

    with {:ok, non_finite} <- validate_non_finite_mode(non_finite_raw, [:error, :zero, :atoms]) do
      cond do
        is_nil(data_format) ->
          {:error, :missing_data_format}

        not is_nil(dims) ->
          with {:ok, _count} <- validate_positive_dims(dims),
               :ok <- validate_binary(binary, {dims, data_format}) do
            do_dequantize(
              binary,
              data_format,
              quant_format,
              fp_pos,
              scale,
              zero_point,
              non_finite
            )
          end

        true ->
          do_dequantize(
            binary,
            data_format,
            quant_format,
            fp_pos,
            scale,
            zero_point,
            non_finite
          )
      end
    end
  end

  @doc """
  Decodes and dequantizes a raw tensor binary directly into a packed little-endian `:f32`
  binary using binary comprehensions with zero intermediate Elixir lists.

  The returned binary can be passed directly to `Nx.from_binary(bin, :f32)` in O(1) time.

  ## Options

    * `:non_finite` - Handling for `NaN`/`Inf` values: `:error` (default) or `:zero`.
  """
  @spec dequantize_binary(binary(), TensorSpec.t() | keyword() | map(), keyword()) ::
          {:ok, binary()} | {:error, term()}
  def dequantize_binary(binary, spec_or_opts, opts \\ [])

  def dequantize_binary(binary, %TensorSpec{} = spec, opts)
      when is_binary(binary) and is_list(opts) do
    with {:ok, _count} <- validate_positive_dims(spec.dims),
         {:ok, non_finite} <- parse_non_finite_opt(opts, [:error, :zero]),
         :ok <- validate_binary(binary, spec) do
      do_dequantize_binary(
        binary,
        spec.data_format,
        spec.quant_format,
        spec.fixed_point_pos,
        spec.scale,
        spec.zero_point,
        non_finite
      )
    end
  end

  def dequantize_binary(binary, spec_opts, opts)
      when is_binary(binary) and (is_list(spec_opts) or is_map(spec_opts)) and is_list(opts) do
    data_format = fetch_opt(spec_opts, :data_format, nil)
    quant_format = fetch_opt(spec_opts, :quant_format, :none)
    fp_pos = fetch_opt(spec_opts, :fixed_point_pos, 0)
    scale = fetch_opt(spec_opts, :scale, 1.0)
    zero_point = fetch_opt(spec_opts, :zero_point, 0)
    dims = fetch_opt(spec_opts, :dims, nil)

    non_finite_raw =
      case Keyword.fetch(opts, :non_finite) do
        {:ok, v} -> v
        :error -> fetch_opt(spec_opts, :non_finite, :error)
      end

    with {:ok, non_finite} <- validate_non_finite_mode(non_finite_raw, [:error, :zero]) do
      cond do
        is_nil(data_format) ->
          {:error, :missing_data_format}

        not is_nil(dims) ->
          with {:ok, _count} <- validate_positive_dims(dims),
               :ok <- validate_binary(binary, {dims, data_format}) do
            do_dequantize_binary(
              binary,
              data_format,
              quant_format,
              fp_pos,
              scale,
              zero_point,
              non_finite
            )
          end

        true ->
          do_dequantize_binary(
            binary,
            data_format,
            quant_format,
            fp_pos,
            scale,
            zero_point,
            non_finite
          )
      end
    end
  end

  @doc """
  Encodes a single finite number into an IEEE-754 binary16 little-endian 2-byte binary.

  Values exceeding the binary16 range saturate cleanly to signed IEEE-754 infinity without
  raising an overflow exception.
  """
  @spec encode_fp16(number()) :: binary()
  def encode_fp16(value) when is_number(value) do
    cond do
      value >= @fp16_overflow ->
        <<0x00, 0x7C>>

      value <= -@fp16_overflow ->
        <<0x00, 0xFC>>

      value == 0 ->
        if negative_float_zero?(value), do: <<0x00, 0x80>>, else: <<0x00, 0x00>>

      abs(value) < 1.0e-10 ->
        if value < 0, do: <<0x00, 0x80>>, else: <<0x00, 0x00>>

      true ->
        <<u32::unsigned-little-32>> = <<value * 1.0::float-little-32>>
        sign = u32 >>> 31 &&& 1
        exp32 = u32 >>> 23 &&& 0xFF
        frac32 = u32 &&& 0x7FFFFF

        u16 =
          cond do
            exp32 == 0 ->
              sign <<< 15

            exp32 == 0xFF ->
              sign <<< 15 ||| 0x7C00

            true ->
              unbiased = exp32 - 127

              cond do
                unbiased > 15 ->
                  sign <<< 15 ||| 0x7C00

                unbiased < -25 ->
                  sign <<< 15

                unbiased < -14 ->
                  # Subnormal binary16 with round-to-nearest-even (including unbiased == -25)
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
  end

  @doc """
  Decodes a single IEEE-754 binary16 little-endian 2-byte binary into an Elixir float.
  """
  @spec decode_fp16(binary(), keyword()) ::
          {:ok, float() | non_finite_atom()}
          | {:error, :invalid_binary | :non_finite_float | :invalid_option}
  def decode_fp16(bin, opts \\ [])

  def decode_fp16(<<u16::unsigned-little-16>>, opts) when is_list(opts) do
    with {:ok, non_finite} <- parse_non_finite_opt(opts, [:error, :zero, :atoms]) do
      decode_fp16_u16(u16, non_finite)
    end
  end

  def decode_fp16(_, _opts), do: {:error, :invalid_binary}

  @doc """
  Encodes a single finite number into a bfloat16 little-endian 2-byte binary.

  Values exceeding the bfloat16 range saturate cleanly to signed IEEE-754 infinity without
  raising an overflow exception.
  """
  @spec encode_bf16(number()) :: binary()
  def encode_bf16(value) when is_number(value) do
    cond do
      value >= @bf16_overflow ->
        <<0x80, 0x7F>>

      value <= -@bf16_overflow ->
        <<0x80, 0xFF>>

      value == 0 ->
        if negative_float_zero?(value), do: <<0x00, 0x80>>, else: <<0x00, 0x00>>

      abs(value) < 1.0e-46 ->
        if value < 0, do: <<0x00, 0x80>>, else: <<0x00, 0x00>>

      true ->
        <<u32::unsigned-little-32>> = <<value * 1.0::float-little-32>>
        bias = 0x7FFF + (u32 >>> 16 &&& 1)
        u16 = (u32 + bias) >>> 16 &&& 0xFFFF
        <<u16::unsigned-little-16>>
    end
  end

  @doc """
  Decodes a single bfloat16 little-endian 2-byte binary into an Elixir float.
  """
  @spec decode_bf16(binary(), keyword()) ::
          {:ok, float() | non_finite_atom()}
          | {:error, :invalid_binary | :non_finite_float | :invalid_option}
  def decode_bf16(bin, opts \\ [])

  def decode_bf16(<<u16::unsigned-little-16>>, opts) when is_list(opts) do
    with {:ok, non_finite} <- parse_non_finite_opt(opts, [:error, :zero, :atoms]) do
      decode_bf16_u16(u16, non_finite)
    end
  end

  def decode_bf16(_, _opts), do: {:error, :invalid_binary}

  # Internal quantization & codec helpers (list paths)

  defp do_quantize(values, data_format, :none, _fp_pos, _scale, _zp) do
    if float_format?(data_format) do
      encode(values, data_format)
    else
      with {:ok, {min_v, max_v}} <- integer_bounds(data_format),
           {:ok, clamped} <- map_numbers(values, fn v -> clamp_round(v, min_v, max_v) end) do
        encode(clamped, data_format)
      end
    end
  end

  defp do_quantize(values, data_format, :dfp, fp_pos, _scale, _zp) when is_integer(fp_pos) do
    with :ok <- validate_fp_pos(fp_pos),
         {:ok, {min_v, max_v}} <- integer_bounds(data_format),
         factor = :math.pow(2.0, fp_pos),
         {:ok, quantized} <-
           map_numbers(values, fn v -> safe_mul_clamp(v, factor, min_v, max_v) end) do
      encode(quantized, data_format)
    end
  end

  defp do_quantize(values, data_format, quant, _fp_pos, scale, zero_point)
       when quant in [:affine, :affine_symmetric] and is_number(scale) and is_integer(zero_point) do
    if scale == 0 or scale == 0.0 do
      {:error, :invalid_scale}
    else
      with {:ok, {min_v, max_v}} <- integer_bounds(data_format),
           zp = if(quant == :affine_symmetric, do: 0, else: zero_point),
           {:ok, quantized} <-
             map_numbers(values, fn v -> safe_div_clamp(v, scale, zp, min_v, max_v) end) do
        encode(quantized, data_format)
      end
    end
  end

  defp do_quantize(_values, _data_format, _quant, _fp_pos, _scale, _zp),
    do: {:error, :unsupported_quant_format}

  defp do_dequantize(binary, data_format, :none, _fp_pos, _scale, _zp, non_finite) do
    with {:ok, values} <- decode(binary, data_format, non_finite: non_finite) do
      map_dequant_values(values, fn v -> v * 1.0 end, 1.0)
    end
  end

  defp do_dequantize(binary, data_format, :dfp, fp_pos, _scale, _zp, non_finite)
       when is_integer(fp_pos) do
    with :ok <- validate_fp_pos(fp_pos),
         {:ok, values} <- decode(binary, data_format, non_finite: non_finite) do
      inv = :math.pow(2.0, -fp_pos)
      map_dequant_values(values, fn v -> v * inv end, inv)
    end
  end

  defp do_dequantize(binary, data_format, quant, _fp_pos, scale, zero_point, non_finite)
       when quant in [:affine, :affine_symmetric] and is_number(scale) and is_integer(zero_point) do
    with {:ok, values} <- decode(binary, data_format, non_finite: non_finite) do
      zp = if quant == :affine_symmetric, do: 0, else: zero_point
      map_dequant_values(values, fn v -> (v - zp) * scale end, scale)
    end
  end

  defp do_dequantize(_binary, _data_format, _quant, _fp_pos, _scale, _zp, _non_finite),
    do: {:error, :unsupported_quant_format}

  # Internal quantization & codec helpers (zero-list binary fast paths)

  defp do_quantize_binary(binary, input_format, count, data_format, :none, _fp_pos, _scale, _zp) do
    cond do
      input_format == :u8 and data_format == :uint8 ->
        {:ok, binary}

      float_format?(data_format) ->
        with {:ok, out_width} <- bytes_per_element(data_format) do
          run_bin_quantize_float(binary, input_format, data_format, count * out_width)
        end

      true ->
        with {:ok, {min_v, max_v}} <- integer_bounds(data_format),
             {:ok, out_width} <- bytes_per_element(data_format) do
          run_bin_quantize_int(
            binary,
            input_format,
            data_format,
            count * out_width,
            fn v -> clamp_round(v, min_v, max_v) end
          )
        end
    end
  end

  defp do_quantize_binary(binary, input_format, count, data_format, :dfp, fp_pos, _scale, _zp)
       when is_integer(fp_pos) do
    with :ok <- validate_fp_pos(fp_pos),
         {:ok, {min_v, max_v}} <- integer_bounds(data_format),
         {:ok, out_width} <- bytes_per_element(data_format) do
      factor = :math.pow(2.0, fp_pos)

      run_bin_quantize_int(
        binary,
        input_format,
        data_format,
        count * out_width,
        fn v -> safe_mul_clamp(v, factor, min_v, max_v) end
      )
    end
  end

  defp do_quantize_binary(binary, input_format, count, data_format, quant, _fp_pos, scale, zp_in)
       when quant in [:affine, :affine_symmetric] and is_number(scale) and is_integer(zp_in) do
    if scale == 0 or scale == 0.0 do
      {:error, :invalid_scale}
    else
      with {:ok, {min_v, max_v}} <- integer_bounds(data_format),
           {:ok, out_width} <- bytes_per_element(data_format) do
        zp = if quant == :affine_symmetric, do: 0, else: zp_in

        run_bin_quantize_int(
          binary,
          input_format,
          data_format,
          count * out_width,
          fn v -> safe_div_clamp(v, scale, zp, min_v, max_v) end
        )
      end
    end
  end

  defp do_quantize_binary(_, _, _, _, _, _, _, _), do: {:error, :unsupported_quant_format}

  defp run_bin_quantize_float(bin, :f32, :fp32, expected_bytes) do
    out = for <<v::float-little-32 <- bin>>, into: <<>>, do: <<v::float-little-32>>
    if Kernel.byte_size(out) == expected_bytes, do: {:ok, out}, else: {:error, :non_finite_float}
  end

  defp run_bin_quantize_float(bin, :f32, :fp64, expected_bytes) do
    out = for <<v::float-little-32 <- bin>>, into: <<>>, do: <<v::float-little-64>>
    if Kernel.byte_size(out) == expected_bytes, do: {:ok, out}, else: {:error, :non_finite_float}
  end

  defp run_bin_quantize_float(bin, :f32, :fp16, expected_bytes) do
    out = for <<v::float-little-32 <- bin>>, into: <<>>, do: encode_fp16(v)
    if Kernel.byte_size(out) == expected_bytes, do: {:ok, out}, else: {:error, :non_finite_float}
  end

  defp run_bin_quantize_float(bin, :f32, :bf16, expected_bytes) do
    out = for <<v::float-little-32 <- bin>>, into: <<>>, do: encode_bf16(v)
    if Kernel.byte_size(out) == expected_bytes, do: {:ok, out}, else: {:error, :non_finite_float}
  end

  defp run_bin_quantize_float(bin, :u8, :fp32, _expected_bytes) do
    {:ok, for(<<v::unsigned-8 <- bin>>, into: <<>>, do: <<v * 1.0::float-little-32>>)}
  end

  defp run_bin_quantize_float(bin, :u8, :fp64, _expected_bytes) do
    {:ok, for(<<v::unsigned-8 <- bin>>, into: <<>>, do: <<v * 1.0::float-little-64>>)}
  end

  defp run_bin_quantize_float(bin, :u8, :fp16, _expected_bytes) do
    {:ok, for(<<v::unsigned-8 <- bin>>, into: <<>>, do: encode_fp16(v))}
  end

  defp run_bin_quantize_float(bin, :u8, :bf16, _expected_bytes) do
    {:ok, for(<<v::unsigned-8 <- bin>>, into: <<>>, do: encode_bf16(v))}
  end

  defp run_bin_quantize_int(bin, :f32, target_fmt, expected_bytes, qfn) do
    out =
      case target_fmt do
        :uint8 ->
          for <<v::float-little-32 <- bin>>, into: <<>>, do: <<qfn.(v)::unsigned-8>>

        :int8 ->
          for <<v::float-little-32 <- bin>>, into: <<>>, do: <<qfn.(v)::signed-8>>

        :bool8 ->
          for <<v::float-little-32 <- bin>>, into: <<>>, do: <<qfn.(v)::unsigned-8>>

        :uint16 ->
          for <<v::float-little-32 <- bin>>, into: <<>>, do: <<qfn.(v)::unsigned-little-16>>

        :int16 ->
          for <<v::float-little-32 <- bin>>, into: <<>>, do: <<qfn.(v)::signed-little-16>>

        :int32 ->
          for <<v::float-little-32 <- bin>>, into: <<>>, do: <<qfn.(v)::signed-little-32>>

        :uint32 ->
          for <<v::float-little-32 <- bin>>, into: <<>>, do: <<qfn.(v)::unsigned-little-32>>

        :int64 ->
          for <<v::float-little-32 <- bin>>, into: <<>>, do: <<qfn.(v)::signed-little-64>>

        :uint64 ->
          for <<v::float-little-32 <- bin>>, into: <<>>, do: <<qfn.(v)::unsigned-little-64>>
      end

    if Kernel.byte_size(out) == expected_bytes, do: {:ok, out}, else: {:error, :non_finite_float}
  end

  defp run_bin_quantize_int(bin, :u8, target_fmt, _expected_bytes, qfn) do
    out =
      case target_fmt do
        :uint8 ->
          for <<v::unsigned-8 <- bin>>, into: <<>>, do: <<qfn.(v)::unsigned-8>>

        :int8 ->
          for <<v::unsigned-8 <- bin>>, into: <<>>, do: <<qfn.(v)::signed-8>>

        :bool8 ->
          for <<v::unsigned-8 <- bin>>, into: <<>>, do: <<qfn.(v)::unsigned-8>>

        :uint16 ->
          for <<v::unsigned-8 <- bin>>, into: <<>>, do: <<qfn.(v)::unsigned-little-16>>

        :int16 ->
          for <<v::unsigned-8 <- bin>>, into: <<>>, do: <<qfn.(v)::signed-little-16>>

        :int32 ->
          for <<v::unsigned-8 <- bin>>, into: <<>>, do: <<qfn.(v)::signed-little-32>>

        :uint32 ->
          for <<v::unsigned-8 <- bin>>, into: <<>>, do: <<qfn.(v)::unsigned-little-32>>

        :int64 ->
          for <<v::unsigned-8 <- bin>>, into: <<>>, do: <<qfn.(v)::signed-little-64>>

        :uint64 ->
          for <<v::unsigned-8 <- bin>>, into: <<>>, do: <<qfn.(v)::unsigned-little-64>>
      end

    {:ok, out}
  end

  defp do_dequantize_binary(
         binary,
         data_format,
         quant_format,
         fp_pos,
         scale,
         zero_point,
         non_finite
       ) do
    with {:ok, width} <- bytes_per_element(data_format),
         :ok <- check_alignment(binary, width),
         {:ok, transform} <- build_dequant_fn(quant_format, fp_pos, scale, zero_point) do
      count = div(Kernel.byte_size(binary), width)
      expected_bytes = count * 4
      run_bin_dequantize(binary, data_format, expected_bytes, transform, non_finite)
    end
  end

  defp build_dequant_fn(:none, _fp_pos, _scale, _zp), do: {:ok, fn v -> v * 1.0 end}

  defp build_dequant_fn(:dfp, fp_pos, _scale, _zp) when is_integer(fp_pos) do
    with :ok <- validate_fp_pos(fp_pos) do
      inv = :math.pow(2.0, -fp_pos)
      {:ok, fn v -> v * inv end}
    end
  end

  defp build_dequant_fn(quant, _fp_pos, scale, zero_point)
       when quant in [:affine, :affine_symmetric] and is_number(scale) and is_integer(zero_point) do
    zp = if quant == :affine_symmetric, do: 0, else: zero_point
    {:ok, fn v -> (v - zp) * scale end}
  end

  defp build_dequant_fn(_, _, _, _), do: {:error, :unsupported_quant_format}

  defp run_bin_dequantize(bin, :uint8, expected, f, _nf) do
    finish_deq_bin(
      for(<<v::unsigned-8 <- bin>>, into: <<>>, do: pack_f32_transform(v, f)),
      expected
    )
  end

  defp run_bin_dequantize(bin, :int8, expected, f, _nf) do
    finish_deq_bin(
      for(<<v::signed-8 <- bin>>, into: <<>>, do: pack_f32_transform(v, f)),
      expected
    )
  end

  defp run_bin_dequantize(bin, :bool8, expected, f, _nf) do
    finish_deq_bin(
      for(<<v::unsigned-8 <- bin>>, into: <<>>, do: pack_f32_transform(v, f)),
      expected
    )
  end

  defp run_bin_dequantize(bin, :uint16, expected, f, _nf) do
    finish_deq_bin(
      for(<<v::unsigned-little-16 <- bin>>, into: <<>>, do: pack_f32_transform(v, f)),
      expected
    )
  end

  defp run_bin_dequantize(bin, :int16, expected, f, _nf) do
    finish_deq_bin(
      for(<<v::signed-little-16 <- bin>>, into: <<>>, do: pack_f32_transform(v, f)),
      expected
    )
  end

  defp run_bin_dequantize(bin, :int32, expected, f, _nf) do
    finish_deq_bin(
      for(<<v::signed-little-32 <- bin>>, into: <<>>, do: pack_f32_transform(v, f)),
      expected
    )
  end

  defp run_bin_dequantize(bin, :uint32, expected, f, _nf) do
    finish_deq_bin(
      for(<<v::unsigned-little-32 <- bin>>, into: <<>>, do: pack_f32_transform(v, f)),
      expected
    )
  end

  defp run_bin_dequantize(bin, :int64, expected, f, _nf) do
    finish_deq_bin(
      for(<<v::signed-little-64 <- bin>>, into: <<>>, do: pack_f32_transform(v, f)),
      expected
    )
  end

  defp run_bin_dequantize(bin, :uint64, expected, f, _nf) do
    finish_deq_bin(
      for(<<v::unsigned-little-64 <- bin>>, into: <<>>, do: pack_f32_transform(v, f)),
      expected
    )
  end

  defp run_bin_dequantize(bin, :fp16, expected, f, non_finite) do
    out =
      for <<u16::unsigned-little-16 <- bin>>, into: <<>> do
        case decode_fp16_u16(u16, non_finite) do
          {:ok, val} -> pack_f32_transform(val, f)
          {:error, :non_finite_float} -> <<>>
        end
      end

    if Kernel.byte_size(out) == expected, do: {:ok, out}, else: {:error, :non_finite_float}
  end

  defp run_bin_dequantize(bin, :bf16, expected, f, non_finite) do
    out =
      for <<u16::unsigned-little-16 <- bin>>, into: <<>> do
        case decode_bf16_u16(u16, non_finite) do
          {:ok, val} -> pack_f32_transform(val, f)
          {:error, :non_finite_float} -> <<>>
        end
      end

    if Kernel.byte_size(out) == expected, do: {:ok, out}, else: {:error, :non_finite_float}
  end

  defp run_bin_dequantize(bin, :fp32, expected, f, non_finite) do
    fast = for <<v::float-little-32 <- bin>>, into: <<>>, do: pack_f32_transform(v, f)

    cond do
      Kernel.byte_size(fast) == expected ->
        {:ok, fast}

      non_finite == :zero ->
        out =
          for <<chunk::binary-4 <- bin>>, into: <<>> do
            case chunk do
              <<v::float-little-32>> -> pack_f32_transform(v, f)
              _ -> pack_f32_transform(0.0, f)
            end
          end

        finish_deq_bin(out, expected)

      true ->
        {:error, :non_finite_float}
    end
  end

  defp run_bin_dequantize(bin, :fp64, expected, f, non_finite) do
    fast = for <<v::float-little-64 <- bin>>, into: <<>>, do: pack_f32_transform(v, f)

    cond do
      Kernel.byte_size(fast) == expected ->
        {:ok, fast}

      non_finite == :zero ->
        out =
          for <<chunk::binary-8 <- bin>>, into: <<>> do
            case chunk do
              <<v::float-little-64>> -> pack_f32_transform(v, f)
              _ -> pack_f32_transform(0.0, f)
            end
          end

        finish_deq_bin(out, expected)

      true ->
        {:error, :non_finite_float}
    end
  end

  defp finish_deq_bin(out, expected) do
    if Kernel.byte_size(out) == expected do
      {:ok, out}
    else
      {:error, :numeric_overflow}
    end
  end

  defp pack_f32_transform(v, f) do
    try do
      res = f.(v)

      cond do
        res > @fp32_max -> <<@fp32_max::float-little-32>>
        res < -@fp32_max -> <<-@fp32_max::float-little-32>>
        true -> <<res::float-little-32>>
      end
    rescue
      ArithmeticError -> <<>>
    end
  end

  # Shared low-level helpers

  defp float_format?(f), do: f in [:fp16, :bf16, :fp32, :fp64]

  defp integer_bounds(:uint8), do: {:ok, {0, 255}}
  defp integer_bounds(:int8), do: {:ok, {-128, 127}}
  defp integer_bounds(:bool8), do: {:ok, {0, 1}}
  defp integer_bounds(:uint16), do: {:ok, {0, 65_535}}
  defp integer_bounds(:int16), do: {:ok, {-32_768, 32_767}}
  defp integer_bounds(:int32), do: {:ok, {-2_147_483_648, 2_147_483_647}}
  defp integer_bounds(:uint32), do: {:ok, {0, 4_294_967_295}}

  defp integer_bounds(:int64),
    do: {:ok, {-9_223_372_036_854_775_808, 9_223_372_036_854_775_807}}

  defp integer_bounds(:uint64), do: {:ok, {0, 18_446_744_073_709_551_615}}
  defp integer_bounds(_), do: {:error, :unsupported_format}

  defp validate_fp_pos(fp_pos) when is_integer(fp_pos) and fp_pos in @fp_pos_min..@fp_pos_max,
    do: :ok

  defp validate_fp_pos(_), do: {:error, :invalid_fixed_point_pos}

  defp validate_positive_dims(dims) when is_list(dims) and dims != [] do
    if Enum.all?(dims, &(is_integer(&1) and &1 > 0)) do
      {:ok, Enum.reduce(dims, 1, fn dim, acc -> acc * dim end)}
    else
      {:error, :invalid_dims}
    end
  end

  defp validate_positive_dims(_), do: {:error, :invalid_dims}

  defp parse_input_format_opt(opts) do
    opts
    |> Keyword.get(:input_format, :f32)
    |> normalize_input_format()
  end

  defp normalize_input_format(:f32), do: {:ok, :f32}
  defp normalize_input_format(:fp32), do: {:ok, :f32}
  defp normalize_input_format(:u8), do: {:ok, :u8}
  defp normalize_input_format(:uint8), do: {:ok, :u8}
  defp normalize_input_format(_), do: {:error, :unsupported_input_format}

  defp input_format_width(:f32), do: {:ok, 4}
  defp input_format_width(:u8), do: {:ok, 1}

  defp parse_non_finite_opt(opts, allowed) do
    opts
    |> Keyword.get(:non_finite, :error)
    |> validate_non_finite_mode(allowed)
  end

  defp validate_non_finite_mode(mode, allowed) do
    if mode in allowed, do: {:ok, mode}, else: {:error, :invalid_option}
  end

  defp negative_float_zero?(value) when is_float(value) do
    <<sign::1, _::63>> = <<value::float-64>>
    sign == 1
  end

  defp negative_float_zero?(_), do: false

  defp clamp_round(value, min_v, max_v) do
    value
    |> round()
    |> max(min_v)
    |> min(max_v)
  end

  defp safe_mul_clamp(v, factor, min_v, max_v) do
    try do
      clamp_round(v * factor, min_v, max_v)
    rescue
      ArithmeticError ->
        if v >= 0, do: max_v, else: min_v
    end
  end

  defp safe_div_clamp(v, scale, zp, min_v, max_v) do
    try do
      clamp_round(v / scale + zp, min_v, max_v)
    rescue
      ArithmeticError ->
        if (v >= 0 and scale > 0) or (v < 0 and scale < 0), do: max_v, else: min_v
    end
  end

  defp map_numbers(values, fun) do
    Enum.reduce_while(values, {:ok, []}, fn
      v, {:ok, acc} when is_number(v) ->
        {:cont, {:ok, [fun.(v) | acc]}}

      v, _ ->
        {:halt, {:error, {:invalid_number, v}}}
    end)
    |> case do
      {:ok, rev} -> {:ok, Enum.reverse(rev)}
      error -> error
    end
  end

  defp map_dequant_values(values, fun, scale) do
    Enum.reduce_while(values, {:ok, []}, fn
      :nan, {:ok, acc} ->
        {:cont, {:ok, [:nan | acc]}}

      :infinity, {:ok, acc} ->
        res = if scale < 0, do: :neg_infinity, else: :infinity
        {:cont, {:ok, [res | acc]}}

      :neg_infinity, {:ok, acc} ->
        res = if scale < 0, do: :infinity, else: :neg_infinity
        {:cont, {:ok, [res | acc]}}

      v, {:ok, acc} ->
        try do
          {:cont, {:ok, [fun.(v) | acc]}}
        rescue
          ArithmeticError ->
            {:halt, {:error, :numeric_overflow}}
        end
    end)
    |> case do
      {:ok, rev} -> {:ok, Enum.reverse(rev)}
      error -> error
    end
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

  defp encode_floats(values, max_mag, pack_fn) do
    Enum.reduce_while(values, {:ok, []}, fn
      v, {:ok, acc} when is_number(v) ->
        if v > max_mag or v < -max_mag do
          {:halt, {:error, {:value_out_of_range, v}}}
        else
          {:cont, {:ok, [pack_fn.(v * 1.0) | acc]}}
        end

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

  defp decode_fp16_u16(u16, non_finite) do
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
        handle_non_finite(non_finite, sign, frac16)

      _ ->
        exp32 = exp16 + 112
        u32 = sign <<< 31 ||| exp32 <<< 23 ||| frac16 <<< 13
        <<val::float-little-32>> = <<u32::unsigned-little-32>>
        {:ok, val}
    end
  end

  defp decode_bf16_u16(u16, non_finite) do
    sign = u16 >>> 15 &&& 1
    exp = u16 >>> 7 &&& 0xFF
    frac = u16 &&& 0x7F

    if exp == 0xFF do
      handle_non_finite(non_finite, sign, frac)
    else
      u32 = u16 <<< 16
      <<val::float-little-32>> = <<u32::unsigned-little-32>>
      {:ok, val}
    end
  end

  defp handle_non_finite(:error, _sign, _frac), do: {:error, :non_finite_float}
  defp handle_non_finite(:zero, _sign, _frac), do: {:ok, 0.0}
  defp handle_non_finite(:atoms, _sign, frac) when frac != 0, do: {:ok, :nan}
  defp handle_non_finite(:atoms, 1, 0), do: {:ok, :neg_infinity}
  defp handle_non_finite(:atoms, 0, 0), do: {:ok, :infinity}

  defp do_decode(bin, :uint8, _nf), do: {:ok, for(<<v::unsigned-8 <- bin>>, do: v)}
  defp do_decode(bin, :int8, _nf), do: {:ok, for(<<v::signed-8 <- bin>>, do: v)}
  defp do_decode(bin, :bool8, _nf), do: {:ok, for(<<v::unsigned-8 <- bin>>, do: v)}
  defp do_decode(bin, :uint16, _nf), do: {:ok, for(<<v::unsigned-little-16 <- bin>>, do: v)}
  defp do_decode(bin, :int16, _nf), do: {:ok, for(<<v::signed-little-16 <- bin>>, do: v)}
  defp do_decode(bin, :int32, _nf), do: {:ok, for(<<v::signed-little-32 <- bin>>, do: v)}
  defp do_decode(bin, :uint32, _nf), do: {:ok, for(<<v::unsigned-little-32 <- bin>>, do: v)}
  defp do_decode(bin, :int64, _nf), do: {:ok, for(<<v::signed-little-64 <- bin>>, do: v)}
  defp do_decode(bin, :uint64, _nf), do: {:ok, for(<<v::unsigned-little-64 <- bin>>, do: v)}

  defp do_decode(bin, :fp16, nf), do: decode_fp16_chunks(bin, nf, [])
  defp do_decode(bin, :bf16, nf), do: decode_bf16_chunks(bin, nf, [])
  defp do_decode(bin, :fp32, nf), do: decode_fp32_chunks(bin, nf, [])
  defp do_decode(bin, :fp64, nf), do: decode_fp64_chunks(bin, nf, [])

  defp decode_fp16_chunks(<<>>, _nf, acc), do: {:ok, Enum.reverse(acc)}

  defp decode_fp16_chunks(<<u16::unsigned-little-16, rest::binary>>, nf, acc) do
    case decode_fp16_u16(u16, nf) do
      {:ok, val} -> decode_fp16_chunks(rest, nf, [val | acc])
      error -> error
    end
  end

  defp decode_bf16_chunks(<<>>, _nf, acc), do: {:ok, Enum.reverse(acc)}

  defp decode_bf16_chunks(<<u16::unsigned-little-16, rest::binary>>, nf, acc) do
    case decode_bf16_u16(u16, nf) do
      {:ok, val} -> decode_bf16_chunks(rest, nf, [val | acc])
      error -> error
    end
  end

  defp decode_fp32_chunks(<<>>, _nf, acc), do: {:ok, Enum.reverse(acc)}

  defp decode_fp32_chunks(<<val::float-little-32, rest::binary>>, nf, acc) do
    decode_fp32_chunks(rest, nf, [val | acc])
  end

  defp decode_fp32_chunks(<<u32::unsigned-little-32, rest::binary>>, nf, acc) do
    sign = u32 >>> 31 &&& 1
    frac = u32 &&& 0x7FFFFF

    case handle_non_finite(nf, sign, frac) do
      {:ok, val} -> decode_fp32_chunks(rest, nf, [val | acc])
      error -> error
    end
  end

  defp decode_fp64_chunks(<<>>, _nf, acc), do: {:ok, Enum.reverse(acc)}

  defp decode_fp64_chunks(<<val::float-little-64, rest::binary>>, nf, acc) do
    decode_fp64_chunks(rest, nf, [val | acc])
  end

  defp decode_fp64_chunks(<<u64::unsigned-little-64, rest::binary>>, nf, acc) do
    sign = u64 >>> 63 &&& 1
    frac = u64 &&& 0x000FFFFFFFFFFFFF

    case handle_non_finite(nf, sign, frac) do
      {:ok, val} -> decode_fp64_chunks(rest, nf, [val | acc])
      error -> error
    end
  end

  defp fetch_opt(opts, key, default) when is_list(opts), do: Keyword.get(opts, key, default)
  defp fetch_opt(opts, key, default) when is_map(opts), do: Map.get(opts, key, default)
end
