defmodule Viplite.Protocol do
  @moduledoc """
  Binary RPC wire protocol codec between `Viplite.Worker` and `priv/viplite_port`.

  Frames travel over an Erlang Port configured with `{:packet, 4}` (4-byte big-endian
  length prefix). Each request begins with `<<opcode::8, req_id::32>>` and each response
  begins with `<<status::8, req_id::32>>`.
  """

  alias Viplite.{DriverInfo, InferenceResult, Network, Status, Tensor, TensorSpec}

  @op_ping 0x01
  @op_driver_info 0x02
  @op_load_network_memory 0x03
  @op_load_network_file 0x04
  @op_unload_network 0x05
  @op_infer 0x06
  @op_infer_dmabuf 0x07
  @op_network_info 0x08
  @op_shutdown 0x09

  @default_device_index 0xFFFFFFFF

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

  @doc """
  Encodes a ping request frame.
  """
  @spec encode_ping(non_neg_integer()) :: binary()
  def encode_ping(req_id) when is_integer(req_id) and req_id >= 0 do
    <<@op_ping::8, req_id::unsigned-big-32>>
  end

  @doc """
  Encodes a driver_info request frame.
  """
  @spec encode_driver_info(non_neg_integer()) :: binary()
  def encode_driver_info(req_id) when is_integer(req_id) and req_id >= 0 do
    <<@op_driver_info::8, req_id::unsigned-big-32>>
  end

  @doc """
  Encodes a load_network_memory request frame.
  """
  @spec encode_load_network_memory(
          non_neg_integer(),
          binary(),
          non_neg_integer(),
          non_neg_integer() | nil
        ) :: binary()
  def encode_load_network_memory(req_id, nbg_binary, timeout_ms \\ 0, device_index \\ nil)
      when is_integer(req_id) and is_binary(nbg_binary) and is_integer(timeout_ms) and
             timeout_ms >= 0 do
    dev_idx = if is_nil(device_index), do: @default_device_index, else: device_index

    <<@op_load_network_memory::8, req_id::unsigned-big-32, timeout_ms::unsigned-big-32,
      dev_idx::unsigned-big-32, byte_size(nbg_binary)::unsigned-big-32, nbg_binary::binary>>
  end

  @doc """
  Encodes a load_network_file request frame.
  """
  @spec encode_load_network_file(
          non_neg_integer(),
          String.t(),
          non_neg_integer(),
          non_neg_integer() | nil
        ) :: {:ok, binary()} | {:error, :invalid_path}
  def encode_load_network_file(req_id, path, timeout_ms \\ 0, device_index \\ nil)
      when is_integer(req_id) and is_binary(path) and is_integer(timeout_ms) and timeout_ms >= 0 do
    path_len = byte_size(path)

    if path_len == 0 or path_len > 65_535 or :binary.match(path, <<0>>) != :nomatch do
      {:error, :invalid_path}
    else
      dev_idx = if is_nil(device_index), do: @default_device_index, else: device_index

      {:ok,
       <<@op_load_network_file::8, req_id::unsigned-big-32, timeout_ms::unsigned-big-32,
         dev_idx::unsigned-big-32, path_len::unsigned-big-16, path::binary>>}
    end
  end

  @doc """
  Encodes an unload_network request frame.
  """
  @spec encode_unload_network(non_neg_integer(), pos_integer()) :: binary()
  def encode_unload_network(req_id, network_id)
      when is_integer(req_id) and is_integer(network_id) and network_id > 0 do
    <<@op_unload_network::8, req_id::unsigned-big-32, network_id::unsigned-big-32>>
  end

  @doc """
  Encodes a network_info request frame.
  """
  @spec encode_network_info(non_neg_integer(), pos_integer()) :: binary()
  def encode_network_info(req_id, network_id)
      when is_integer(req_id) and is_integer(network_id) and network_id > 0 do
    <<@op_network_info::8, req_id::unsigned-big-32, network_id::unsigned-big-32>>
  end

  @doc """
  Encodes an infer request frame.
  """
  @spec encode_infer(non_neg_integer(), pos_integer(), [binary()]) :: binary()
  def encode_infer(req_id, network_id, inputs)
      when is_integer(req_id) and is_integer(network_id) and network_id > 0 and is_list(inputs) do
    encoded_inputs =
      Enum.map(inputs, fn bin ->
        <<byte_size(bin)::unsigned-big-32, bin::binary>>
      end)

    IO.iodata_to_binary([
      <<@op_infer::8, req_id::unsigned-big-32, network_id::unsigned-big-32,
        length(inputs)::unsigned-big-32>>,
      encoded_inputs
    ])
  end

  @doc """
  Encodes an infer_dmabuf request frame from `{fd, byte_size}` input and output lists.
  """
  @spec encode_infer_dmabuf(
          non_neg_integer(),
          pos_integer(),
          [{non_neg_integer(), pos_integer()}],
          [{non_neg_integer(), pos_integer()}]
        ) :: binary()
  def encode_infer_dmabuf(req_id, network_id, input_fds, output_fds)
      when is_integer(req_id) and is_integer(network_id) and network_id > 0 and
             is_list(input_fds) and is_list(output_fds) do
    in_pairs = Enum.map(input_fds, fn {fd, sz} -> <<fd::signed-big-32, sz::unsigned-big-32>> end)

    out_pairs =
      Enum.map(output_fds, fn {fd, sz} -> <<fd::signed-big-32, sz::unsigned-big-32>> end)

    IO.iodata_to_binary([
      <<@op_infer_dmabuf::8, req_id::unsigned-big-32, network_id::unsigned-big-32,
        length(input_fds)::unsigned-big-32>>,
      in_pairs,
      <<length(output_fds)::unsigned-big-32>>,
      out_pairs
    ])
  end

  @doc """
  Encodes a graceful shutdown request frame.
  """
  @spec encode_shutdown(non_neg_integer()) :: binary()
  def encode_shutdown(req_id) when is_integer(req_id) and req_id >= 0 do
    <<@op_shutdown::8, req_id::unsigned-big-32>>
  end

  @doc """
  Decodes a response frame for `op`, returning `{:ok, req_id, value}` or `{:error, req_id, reason}`.
  """
  @spec decode_response(op(), binary()) ::
          {:ok, non_neg_integer(), term()}
          | {:error, non_neg_integer() | nil, term()}
  def decode_response(op, <<0::8, req_id::unsigned-big-32, payload::binary>>) do
    case decode_ok_payload(op, payload) do
      {:ok, value} -> {:ok, req_id, value}
      {:error, reason} -> {:error, req_id, reason}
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
    {:error, req_id, :malformed_response}
  end

  def decode_response(_op, _binary) do
    {:error, nil, :malformed_response}
  end

  @doc """
  Decodes a request frame into a structured tuple (primarily useful for mock transports and tests).
  """
  @spec decode_request(binary()) ::
          {:ok, non_neg_integer(), tuple()} | {:error, :malformed_request}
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
          in_count::unsigned-big-32, rest::binary>>
      ) do
    with {:ok, in_fds, rest} <- decode_fd_pairs(rest, in_count, []),
         <<out_count::unsigned-big-32, rest::binary>> <- rest,
         {:ok, out_fds, <<>>} <- decode_fd_pairs(rest, out_count, []) do
      {:ok, req_id, {:infer_dmabuf, network_id, in_fds, out_fds}}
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
        {:error, :malformed_response}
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
        {:error, :malformed_response}
    end
  end

  defp decode_ok_payload(
         :infer_dmabuf,
         <<time_us::unsigned-big-32, cycles::unsigned-big-32>>
       ) do
    {:ok, %{inference_time_us: time_us, total_cycles: cycles}}
  end

  defp decode_ok_payload(_op, _payload), do: {:error, :malformed_response}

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
      _ -> {:error, :malformed_response}
    end
  end

  defp decode_network(_), do: {:error, :malformed_response}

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
      spec = %TensorSpec{
        index: idx,
        name: name,
        dims: dims,
        data_format: Tensor.data_format_from_code(data_fmt),
        quant_format: Tensor.quant_format_from_code(quant_fmt),
        fixed_point_pos: fp_pos,
        scale: scale,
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

  defp decode_fd_pairs(rest, 0, acc), do: {:ok, Enum.reverse(acc), rest}

  defp decode_fd_pairs(
         <<fd::signed-big-32, size::unsigned-big-32, rest::binary>>,
         remaining,
         acc
       ) do
    decode_fd_pairs(rest, remaining - 1, [{fd, size} | acc])
  end

  defp decode_fd_pairs(_, _, _), do: {:error, :malformed_request}
end
