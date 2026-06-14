defmodule Viplite do
  @moduledoc """
  Process-isolated VeriSilicon VIPLite NPU runtime for Elixir on Linux and Nerves.

  `Viplite` runs all calls to the proprietary vendor NPU libraries (`libNBGlinker.so` on
  VIPLite 2.x or `libVIPlite.so` on VIPLite 1.x) inside a dedicated C port worker process
  (`priv/viplite_port`) loaded dynamically via `dlopen/2`. Vendor crashes cannot take down
  the BEAM VM, and the port executable compiles cleanly on any host or cross-toolchain with
  zero link-time dependency on proprietary vendor libraries.

  ## Example

      {:ok, npu} = Viplite.start_link()
      {:ok, info} = Viplite.driver_info(npu)

      if info.loaded do
        {:ok, net} = Viplite.load_network_file(npu, "/path/to/model.nb")
        {:ok, [output_bin]} = Viplite.infer(npu, net, [input_bin])
        :ok = Viplite.unload_network(npu, net)
      end

  ## Supervision

  `Viplite` implements `child_spec/1`, so you can place it directly in an OTP supervisor:

      children = [
        {Viplite, name: MyApp.NPU}
      ]
  """

  alias Viplite.{DriverInfo, InferenceResult, Network, Protocol, Worker}

  @type server :: GenServer.server()
  @type network_ref :: Network.t() | pos_integer()

  @doc """
  Returns a child specification for supervising a `Viplite.Worker`.
  """
  @spec child_spec([Worker.option()]) :: Supervisor.child_spec()
  def child_spec(opts) when is_list(opts) do
    id = Keyword.get(opts, :name, __MODULE__)

    %{
      id: id,
      start: {__MODULE__, :start_link, [opts]},
      type: :worker,
      restart: :permanent,
      shutdown: 5_000
    }
  end

  @doc """
  Starts a linked `Viplite.Worker` managing an isolated `viplite_port` OS process.

  See `Viplite.Worker.start_link/1` for supported options.
  """
  @spec start_link([Worker.option()]) :: GenServer.on_start()
  def start_link(opts \\ []) when is_list(opts) do
    Worker.start_link(opts)
  end

  @doc """
  Gracefully shuts down the worker process and destroys the VIPLite context.
  """
  @spec stop(server(), timeout()) :: :ok
  def stop(server, timeout \\ 5_000) do
    GenServer.stop(server, :normal, timeout)
  end

  @doc """
  Checks liveness of the isolated port worker without forcing library initialization.
  """
  @spec ping(server(), timeout()) ::
          {:ok, %{loaded: boolean(), protocol_version: pos_integer()}} | {:error, term()}
  def ping(server, timeout \\ :default) do
    Worker.call_op(server, :ping, &Protocol.encode_ping/1, timeout)
  end

  @doc """
  Queries driver load status, ABI version, hardware CID, device/core counts, and DMA-BUF support.

  Returns `{:ok, %Viplite.DriverInfo{loaded: false, ...}}` cleanly when no vendor library is
  installed on the host.
  """
  @spec driver_info(server(), timeout()) :: {:ok, DriverInfo.t()} | {:error, term()}
  def driver_info(server, timeout \\ :default) do
    Worker.driver_info(server, timeout)
  end

  @doc """
  Loads and prepares a compiled NBG (`.nb`) network directly from raw binary bytes.

  ## Options

    * `:timeout_ms` - Optional hardware execution timeout in milliseconds (`0` uses driver default).
    * `:device_index` - Optional target NPU device index (`nil` uses driver default).
    * `:call_timeout` - `GenServer` / port RPC timeout in milliseconds.
  """
  @spec load_network(server(), binary(), keyword()) :: {:ok, Network.t()} | {:error, term()}
  def load_network(server, nbg_binary, opts \\ []) when is_binary(nbg_binary) and is_list(opts) do
    Worker.load_network(server, nbg_binary, opts)
  end

  @doc """
  Loads and prepares a compiled NBG (`.nb`) network from a filesystem path.

  Accepts the same options as `load_network/3`.
  """
  @spec load_network_file(server(), String.t(), keyword()) ::
          {:ok, Network.t()} | {:error, term()}
  def load_network_file(server, path, opts \\ []) when is_binary(path) and is_list(opts) do
    Worker.load_network_file(server, path, opts)
  end

  @doc """
  Queries metadata for a currently loaded network by struct or numeric ID.
  """
  @spec network_info(server(), network_ref(), timeout()) ::
          {:ok, Network.t()} | {:error, term()}
  def network_info(server, network_ref, timeout \\ :default) do
    with {:ok, id} <- resolve_network_id(network_ref) do
      Worker.call_op(server, :network_info, &Protocol.encode_network_info(&1, id), timeout)
    end
  end

  @doc """
  Unloads a prepared network and frees its NPU input/output buffers.
  """
  @spec unload_network(server(), network_ref(), timeout()) :: :ok | {:error, term()}
  def unload_network(server, network_ref, timeout \\ :default) do
    with {:ok, id} <- resolve_network_id(network_ref),
         {:ok, :ok} <-
           Worker.call_op(
             server,
             :unload_network,
             &Protocol.encode_unload_network(&1, id),
             timeout
           ) do
      :ok
    end
  end

  @doc """
  Runs synchronous inference on a loaded network and returns `{:ok, output_binaries}`.

  Each element in `input_binaries` must match the exact logical byte size of the corresponding
  input tensor in `network.inputs`.
  """
  @spec infer(server(), network_ref(), [binary()], timeout()) ::
          {:ok, [binary()]} | {:error, term()}
  def infer(server, network_ref, input_binaries, timeout \\ :default) do
    case infer_with_stats(server, network_ref, input_binaries, timeout) do
      {:ok, %InferenceResult{outputs: outputs}} -> {:ok, outputs}
      {:error, reason} -> {:error, reason}
    end
  end

  @doc """
  Runs synchronous inference and returns outputs alongside hardware profiling counters
  (`inference_time_us` and `total_cycles`).
  """
  @spec infer_with_stats(server(), network_ref(), [binary()], timeout()) ::
          {:ok, InferenceResult.t()} | {:error, term()}
  def infer_with_stats(server, network_ref, input_binaries, timeout \\ :default) do
    with {:ok, id} <- resolve_network_id(network_ref),
         :ok <- validate_binary_inputs(input_binaries) do
      Worker.infer_with_stats(server, id, input_binaries, timeout)
    end
  end

  @doc """
  Runs optional zero-copy inference on Linux using DMA-BUF `{fd, byte_size}` descriptors.

  Requires `vip_create_buffer_from_fd` in the loaded VIPLite driver and Linux `pidfd_getfd/2`
  support. Returns `{:error, :not_supported}` on non-Linux hosts or drivers without FD import.
  """
  @spec infer_dmabuf(
          server(),
          network_ref(),
          [{non_neg_integer(), pos_integer()}],
          [{non_neg_integer(), pos_integer()}],
          timeout()
        ) ::
          {:ok, %{inference_time_us: non_neg_integer(), total_cycles: non_neg_integer()}}
          | {:error, term()}
  def infer_dmabuf(server, network_ref, input_fds, output_fds, timeout \\ :default) do
    with {:ok, id} <- resolve_network_id(network_ref),
         :ok <- validate_fd_list(input_fds),
         :ok <- validate_fd_list(output_fds) do
      Worker.call_op(
        server,
        :infer_dmabuf,
        fn req_id -> Protocol.encode_infer_dmabuf(req_id, id, input_fds, output_fds) end,
        timeout
      )
    end
  end

  defp resolve_network_id(%Network{id: id}) when is_integer(id) and id > 0, do: {:ok, id}
  defp resolve_network_id(id) when is_integer(id) and id > 0, do: {:ok, id}
  defp resolve_network_id(_), do: {:error, :invalid_network_id}

  defp validate_binary_inputs(inputs) when is_list(inputs) do
    if Enum.all?(inputs, &is_binary/1), do: :ok, else: {:error, :invalid_inputs}
  end

  defp validate_binary_inputs(_), do: {:error, :invalid_inputs}

  defp validate_fd_list(fds) when is_list(fds) do
    valid? =
      Enum.all?(fds, fn
        {fd, size} when is_integer(fd) and fd >= 0 and is_integer(size) and size > 0 -> true
        _ -> false
      end)

    if valid?, do: :ok, else: {:error, :invalid_dmabuf_descriptors}
  end

  defp validate_fd_list(_), do: {:error, :invalid_dmabuf_descriptors}
end
