defmodule Viplite.Protocol do
  @moduledoc false

  alias Viplite.{DriverInfo, Error, InferenceResult, Network, Status, Tensor, TensorSpec}

  @op_ping 0x01
  @op_driver_info 0x02
  @op_load_network_memory 0x03
  @op_load_network_file 0x04
  @op_unload_network 0x05
  @op_infer 0x06
  @op_infer_dmabuf 0x07
  @op_network_info 0x08
  @op_shutdown 0x09

  @kind_binary 0
  @kind_dmabuf 1

  @default_device_index 0xFFFFFFFF
  @max_frame_bytes 256 * 1024 * 1024
  @max_dmabuf_fds 64

  @type op ::
          :ping
          | :driver_info
          | :load_network_memory
          | :load_network_file
          | :unload_network
          | :infer
          | :infer_dmabuf
          | :network_info
          | :shutdown

  @type dmabuf_input :: {:binary, binary()} | {:dmabuf, non_neg_integer(), pos_integer()}
  @type dmabuf_output :: :binary | {:dmabuf, non_neg_integer(), pos_integer()}

  @spec max_frame_bytes() :: pos_integer()
  def max_frame_bytes, do: @max_frame_bytes

  @spec max_dmabuf_fds() :: pos_integer()
  def max_dmabuf_fds, do: @max_dmabuf_fds

  @spec encode_ping(non_neg_integer()) :: binary()
  def encode_ping(req_id) when is_integer(req_id) and req_id >= 0 do
    <<@op_ping::8, req_id::unsigned-big-32>>
  end

  @spec encode_driver_info(non_neg_integer()) :: binary()
  def encode_driver_info(req_id) when is_integer(req_id) and req_id >= 0 do
    <<@op_driver_info::8, req_id::unsigned-big-32>>
  end

  @spec encode_load_network_memory(
          non_neg_integer(),
          binary(),
          non_neg_integer(),
          non_neg_integer() | nil
        ) :: iodata()
  def encode_load_network_memory(req_id, nbg_binary, timeout_ms \\ 0, device_index \\ nil)
      when is_integer(req_id) and is_binary(nbg_binary) and is_integer(timeout_ms) and
             timeout_ms >= 0 do
    dev_idx = if is_nil(device_index), do: @default_device_index, else: device_index

    [
      <<@op_load_network_memory::8, req_id::unsigned-big-32, timeout_ms::unsigned-big-32,
        dev_idx::unsigned-big-32, byte_size(nbg_binary)::unsigned-big-32>>,
      nbg_binary
    ]
  end

  @spec encode_load_network_file(
          non_neg_integer(),
          String.t(),
          non_neg_integer(),
          non_neg_integer() | nil
        ) :: {:ok, binary()} | {:error, Error.t()}
  def encode_load_network_file(req_id, path, timeout_ms \\ 0, device_index \\ nil)
      when is_integer(req_id) and is_binary(path) and is_integer(timeout_ms) and timeout_ms >= 0 do
    path_len = byte_size(path)

    if path_len == 0 or path_len > 65_535 or :binary.match(path, <<0>>) != :nomatch do
      {:error, Error.new(:invalid_path, nil, "Invalid or NUL-containing NBG file path")}
    else
      dev_idx = if is_nil(device_index), do: @default_device_index, else: device_index

      {:ok,
       <<@op_load_network_file::8, req_id::unsigned-big-32, timeout_ms::unsigned-big-32,
         dev_idx::unsigned-big-32, path_len::unsigned-big-16, path::binary>>}
    end
  end

  @spec encode_unload_network(non_neg_integer(), pos_integer()) :: binary()
  def encode_unload_network(req_id, network_id)
      when is_integer(req_id) and is_integer(network_id) and network_id > 0 do
    <<@op_unload_network::8, req_id::unsigned-big-32, network_id::unsigned-big-32>>
  end

  @spec encode_network_info(non_neg_integer(), pos_integer()) :: binary()
  def encode_network_info(req_id, network_id)
      when is_integer(req_id) and is_integer(network_id) and network_id > 0 do
    <<@op_network_info::8, req_id::unsigned-big-32, network_id::unsigned-big-32>>
  end

  @spec encode_infer(non_neg_integer(), pos_integer(), [binary()]) :: iodata()
  def encode_infer(req_id, network_id, inputs)
      when is_integer(req_id) and is_integer(network_id) and network_id > 0 and is_list(inputs) do
    encoded_inputs =
      Enum.map(inputs, fn bin ->
        [<<byte_size(bin)::unsigned-big-32>>, bin]
      end)

    [
      <<@op_infer::8, req_id::unsigned-big-32, network_id::unsigned-big-32,
        length(inputs)::unsigned-big-32>>,
      encoded_inputs
    ]
  end

  @spec extract_dmabuf_fds([dmabuf_input()], [dmabuf_output()]) :: [non_neg_integer()]
  def extract_dmabuf_fds(inputs, outputs) when is_list(inputs) and is_list(outputs) do
    in_fds =
      for {:dmabuf, fd, _sz} <- inputs do
        fd
      end

    out_fds =
      for {:dmabuf, fd, _sz} <- outputs do
        fd
      end

    in_fds ++ out_fds
  end

  @spec encode_infer_dmabuf(non_neg_integer(), pos_integer(), [dmabuf_input()], [dmabuf_output()]) ::
          iodata()
  def encode_infer_dmabuf(req_id, network_id, inputs, outputs)
      when is_integer(req_id) and is_integer(network_id) and network_id > 0 and
             is_list(inputs) and is_list(outputs) do
    fd_count = length(extract_dmabuf_fds(inputs, outputs))

    encoded_inputs =
      Enum.map(inputs, fn
        {:binary, bin} -> [<<@kind_binary::8, byte_size(bin)::unsigned-big-32>>, bin]
        {:dmabuf, _fd, sz} -> <<@kind_dmabuf::8, sz::unsigned-big-32>>
      end)

    encoded_outputs =
      Enum.map(outputs, fn
        :binary -> <<@kind_binary::8>>
        {:dmabuf, _fd, sz} -> <<@kind_dmabuf::8, sz::unsigned-big-32>>
      end)

    [
      <<@op_infer_dmabuf::8, req_id::unsigned-big-32, network_id::unsigned-big-32,
        fd_count::unsigned-big-32, length(inputs)::unsigned-big-32>>,
      encoded_inputs,
      <<length(outputs)::unsigned-big-32>>,
      encoded_outputs
    ]
  end

  @spec encode_shutdown(non_neg_integer()) :: binary()
  def encode_shutdown(req_id) when is_integer(req_id) and req_id >= 0 do
    <<@op_shutdown::8, req_id::unsigned-big-32>>
  end

  @spec decode_response(op(), binary()) ::
          {:ok, non_neg_integer(), term()}
          | {:error, non_neg_integer() | nil, Error.t()}
  def decode_response(op, <<0::8, req_id::unsigned-big-32, payload::binary>>) do
    case decode_ok_payload(op, payload) do
      {:ok, value} -> {:ok, req_id, value}
      {:error, %Error{} = err} -> {:error, req_id, err}
    end
  end

  def decode_response(
        _op,
        <<err_code::8, req_id::unsigned-big-32, vip_status::signed-big-32,
          msg_len::unsigned-big-16, msg::binary-size(msg_len)>>
      )
      when err_code != 0 do
    {:error, req_id, Status.from_port_error(err_code, vip_status, msg)}
  end

  def decode_response(_op, <<_::8, req_id::unsigned-big-32, _rest::binary>>) do
    {:error, req_id, Error.new(:malformed_response)}
  end

  def decode_response(_op, _binary) do
    {:error, nil, Error.new(:malformed_response)}
  end

  @spec decode_request(iodata()) ::
          {:ok, non_neg_integer(), tuple()} | {:error, :malformed_request}
  def decode_request(frame) when is_list(frame) do
    decode_request(IO.iodata_to_binary(frame))
  end

  def decode_request(<<@op_ping::8, req_id::unsigned-big-32>>) do
    {:ok, req_id, {:ping}}
  end

  def decode_request(<<@op_driver_info::8, req_id::unsigned-big-32>>) do
    {:ok, req_id, {:driver_info}}
  end

  def decode_request(
        <<@op_load_network_memory::8, req_id::unsigned-big-32, timeout_ms::unsigned-big-32,
          dev_idx::unsigned-big-32, nbg_len::unsigned-big-32, nbg::binary-size(nbg_len)>>
      ) do
    device = if dev_idx == @default_device_index, do: nil, else: dev_idx
    {:ok, req_id, {:load_network_memory, nbg, timeout_ms, device}}
  end

  def decode_request(
        <<@op_load_network_file::8, req_id::unsigned-big-32, timeout_ms::unsigned-big-32,
          dev_idx::unsigned-big-32, path_len::unsigned-big-16, path::binary-size(path_len)>>
      ) do
    device = if dev_idx == @default_device_index, do: nil, else: dev_idx
    {:ok, req_id, {:load_network_file, path, timeout_ms, device}}
  end

  def decode_request(
        <<@op_unload_network::8, req_id::unsigned-big-32, network_id::unsigned-big-32>>
      ) do
    {:ok, req_id, {:unload_network, network_id}}
  end

  def decode_request(
        <<@op_network_info::8, req_id::unsigned-big-32, network_id::unsigned-big-32>>
      ) do
    {:ok, req_id, {:network_info, network_id}}
  end

  def decode_request(
        <<@op_infer::8, req_id::unsigned-big-32, network_id::unsigned-big-32,
          count::unsigned-big-32, rest::binary>>
      ) do
    case decode_binary_list(rest, count, []) do
      {:ok, inputs, <<>>} -> {:ok, req_id, {:infer, network_id, inputs}}
      _ -> {:error, :malformed_request}
    end
  end

  def decode_request(
        <<@op_infer_dmabuf::8, req_id::unsigned-big-32, network_id::unsigned-big-32,
          fd_count::unsigned-big-32, in_count::unsigned-big-32, rest::binary>>
      ) do
    with {:ok, inputs, rest} <- decode_dmabuf_inputs(rest, in_count, []),
         <<out_count::unsigned-big-32, rest::binary>> <- rest,
         {:ok, outputs, <<>>} <- decode_dmabuf_outputs(rest, out_count, []) do
      {:ok, req_id, {:infer_dmabuf, network_id, fd_count, inputs, outputs}}
    else
      _ -> {:error, :malformed_request}
    end
  end

  def decode_request(<<@op_shutdown::8, req_id::unsigned-big-32>>) do
    {:ok, req_id, {:shutdown}}
  end

  def decode_request(_), do: {:error, :malformed_request}

  # Internal payload decoders

  defp decode_ok_payload(:ping, <<loaded::8, protocol_version::unsigned-big-32>>) do
    {:ok, %{loaded: loaded != 0, protocol_version: protocol_version}}
  end

  defp decode_ok_payload(
         :driver_info,
         <<loaded::8, ready_code::8, init_status::signed-big-32, lib_len::unsigned-big-16,
           lib_path::binary-size(lib_len), err_len::unsigned-big-16,
           err_msg::binary-size(err_len), version::unsigned-big-32, cid::unsigned-big-32,
           dev_count::unsigned-big-32, rest::binary>>
       ) do
    case decode_u32_list(rest, dev_count, []) do
      {:ok, core_counts, <<dmabuf::8>>} ->
        {:ok,
         %DriverInfo{
           loaded: loaded != 0,
           library_path: if(lib_len > 0, do: lib_path, else: nil),
           version: version,
           version_tuple: DriverInfo.decode_version(version),
           cid: cid,
           device_count: dev_count,
           core_counts: core_counts,
           dmabuf_supported: dmabuf != 0,
           init_error: Status.readiness_error(ready_code, init_status),
           error_detail: if(err_len > 0, do: err_msg, else: nil)
         }}

      _ ->
        {:error, Error.new(:malformed_response)}
    end
  end

  defp decode_ok_payload(op, payload)
       when op in [:load_network_memory, :load_network_file, :network_info] do
    decode_network(payload)
  end

  defp decode_ok_payload(:unload_network, <<>>), do: {:ok, :ok}
  defp decode_ok_payload(:shutdown, <<>>), do: {:ok, :ok}

  defp decode_ok_payload(
         :infer,
         <<time_us::unsigned-big-32, cycles::unsigned-big-32, out_count::unsigned-big-32,
           rest::binary>>
       ) do
    case decode_binary_list(rest, out_count, []) do
      {:ok, outputs, <<>>} ->
        {:ok,
         %InferenceResult{
           outputs: outputs,
           inference_time_us: time_us,
           total_cycles: cycles
         }}

      _ ->
        {:error, Error.new(:malformed_response)}
    end
  end

  defp decode_ok_payload(
         :infer_dmabuf,
         <<time_us::unsigned-big-32, cycles::unsigned-big-32, out_count::unsigned-big-32,
           rest::binary>>
       ) do
    case decode_dmabuf_response_outputs(rest, out_count, []) do
      {:ok, outputs, <<>>} ->
        {:ok,
         %InferenceResult{
           outputs: outputs,
           inference_time_us: time_us,
           total_cycles: cycles
         }}

      _ ->
        {:error, Error.new(:malformed_response)}
    end
  end

  defp decode_ok_payload(_op, _payload), do: {:error, Error.new(:malformed_response)}

  defp decode_network(
         <<id::unsigned-big-32, name_len::unsigned-big-16, name::binary-size(name_len),
           pool_size::unsigned-big-32, core_count::unsigned-big-32, in_count::unsigned-big-32,
           rest::binary>>
       ) do
    with {:ok, inputs, rest} <- decode_tensors(rest, in_count, 0, []),
         <<out_count::unsigned-big-32, rest::binary>> <- rest,
         {:ok, outputs, <<>>} <- decode_tensors(rest, out_count, 0, []) do
      {:ok,
       %Network{
         id: id,
         name: name,
         memory_pool_size: pool_size,
         core_count: core_count,
         inputs: inputs,
         outputs: outputs
       }}
    else
      _ -> {:error, Error.new(:malformed_response)}
    end
  end

  defp decode_network(_), do: {:error, Error.new(:malformed_response)}

  defp decode_tensors(rest, 0, _idx, acc), do: {:ok, Enum.reverse(acc), rest}

  defp decode_tensors(
         <<name_len::unsigned-big-16, name::binary-size(name_len), ndims::8, rest::binary>>,
         remaining,
         idx,
         acc
       ) do
    with {:ok, dims, rest} <- decode_u32_list(rest, ndims, []),
         <<data_fmt::unsigned-big-32, quant_fmt::unsigned-big-32, fp_pos::signed-big-32,
           scale::float-big-32, zero_point::signed-big-32, byte_size::unsigned-big-32,
           rest::binary>> <- rest do
      quant = Tensor.quant_format_from_code(quant_fmt)
      norm_scale = if quant in [:affine, :affine_symmetric] or scale != 0.0, do: scale, else: 1.0

      spec = %TensorSpec{
        index: idx,
        name: name,
        dims: dims,
        data_format: Tensor.data_format_from_code(data_fmt),
        quant_format: quant,
        fixed_point_pos: fp_pos,
        scale: norm_scale,
        zero_point: zero_point,
        byte_size: byte_size
      }

      decode_tensors(rest, remaining - 1, idx + 1, [spec | acc])
    else
      _ -> {:error, :malformed_response}
    end
  end

  defp decode_tensors(_, _, _, _), do: {:error, :malformed_response}

  defp decode_u32_list(rest, 0, acc), do: {:ok, Enum.reverse(acc), rest}

  defp decode_u32_list(<<val::unsigned-big-32, rest::binary>>, remaining, acc) do
    decode_u32_list(rest, remaining - 1, [val | acc])
  end

  defp decode_u32_list(_, _, _), do: {:error, :malformed_response}

  defp decode_binary_list(rest, 0, acc), do: {:ok, Enum.reverse(acc), rest}

  defp decode_binary_list(
         <<len::unsigned-big-32, chunk::binary-size(len), rest::binary>>,
         remaining,
         acc
       ) do
    decode_binary_list(rest, remaining - 1, [chunk | acc])
  end

  defp decode_binary_list(_, _, _), do: {:error, :malformed_response}

  defp decode_dmabuf_inputs(rest, 0, acc), do: {:ok, Enum.reverse(acc), rest}

  defp decode_dmabuf_inputs(
         <<@kind_binary::8, len::unsigned-big-32, chunk::binary-size(len), rest::binary>>,
         remaining,
         acc
       ) do
    decode_dmabuf_inputs(rest, remaining - 1, [{:binary, chunk} | acc])
  end

  defp decode_dmabuf_inputs(
         <<@kind_dmabuf::8, size::unsigned-big-32, rest::binary>>,
         remaining,
         acc
       ) do
    decode_dmabuf_inputs(rest, remaining - 1, [{:dmabuf, size} | acc])
  end

  defp decode_dmabuf_inputs(_, _, _), do: {:error, :malformed_request}

  defp decode_dmabuf_outputs(rest, 0, acc), do: {:ok, Enum.reverse(acc), rest}

  defp decode_dmabuf_outputs(<<@kind_binary::8, rest::binary>>, remaining, acc) do
    decode_dmabuf_outputs(rest, remaining - 1, [:binary | acc])
  end

  defp decode_dmabuf_outputs(
         <<@kind_dmabuf::8, size::unsigned-big-32, rest::binary>>,
         remaining,
         acc
       ) do
    decode_dmabuf_outputs(rest, remaining - 1, [{:dmabuf, size} | acc])
  end

  defp decode_dmabuf_outputs(_, _, _), do: {:error, :malformed_request}

  defp decode_dmabuf_response_outputs(rest, 0, acc), do: {:ok, Enum.reverse(acc), rest}

  defp decode_dmabuf_response_outputs(
         <<@kind_binary::8, len::unsigned-big-32, chunk::binary-size(len), rest::binary>>,
         remaining,
         acc
       ) do
    decode_dmabuf_response_outputs(rest, remaining - 1, [chunk | acc])
  end

  defp decode_dmabuf_response_outputs(<<@kind_dmabuf::8, rest::binary>>, remaining, acc) do
    decode_dmabuf_response_outputs(rest, remaining - 1, [:dmabuf | acc])
  end

  defp decode_dmabuf_response_outputs(_, _, _), do: {:error, :malformed_response}
end
