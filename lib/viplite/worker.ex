defmodule Viplite.Worker do
  @moduledoc """
  Supervised `GenServer` owning an isolated `viplite_port` OS worker process.

  All calls into the closed-source VeriSilicon VIPLite runtime execute inside the
  external OS process, preventing vendor faults from crashing the BEAM VM and allowing
  standard OTP supervision to restart the worker cleanly.
  """

  use GenServer

  alias Viplite.{DriverInfo, InferenceResult, Network, Protocol}

  @default_request_timeout 30_000
  @shutdown_timeout 2_000

  @type option ::
          {:name, GenServer.name()}
          | {:library_path, String.t() | nil}
          | {:verbose, boolean()}
          | {:port_executable, String.t()}
          | {:request_timeout, timeout()}
          | {:transport, {module(), term()}}

  defstruct [
    :transport_kind,
    :port,
    :mock_mod,
    :mock_state,
    :request_timeout,
    next_req_id: 1
  ]

  @doc """
  Starts a linked `Viplite.Worker` process.

  ## Options

    * `:name` - Optional `GenServer` registration name.
    * `:library_path` - Path to `libNBGlinker.so` / `libVIPlite.so` or a directory containing it.
    * `:verbose` - When `true`, routes vendor library stdout messages to stderr (default `false`).
    * `:port_executable` - Override path to the compiled `viplite_port` executable.
    * `:request_timeout` - Default RPC timeout in milliseconds (default `30_000`).
    * `:transport` - Optional `{module, opts}` mock transport for unit testing.
  """
  @spec start_link([option()]) :: GenServer.on_start()
  def start_link(opts \\ []) when is_list(opts) do
    {gen_opts, worker_opts} = Keyword.split(opts, [:name])
    GenServer.start_link(__MODULE__, worker_opts, gen_opts)
  end

  @doc """
  Returns the default path to the compiled `viplite_port` binary.
  """
  @spec default_port_executable() :: String.t()
  def default_port_executable do
    :viplite
    |> :code.priv_dir()
    |> List.to_string()
    |> Path.join("viplite_port")
  end

  @doc false
  @spec call_op(GenServer.server(), Protocol.op(), (non_neg_integer() -> binary()), timeout()) ::
          {:ok, term()} | {:error, term()}
  def call_op(server, op, frame_builder, timeout \\ @default_request_timeout) do
    GenServer.call(server, {:rpc, op, frame_builder, timeout}, call_timeout(timeout))
  end

  # GenServer callbacks

  @impl true
  def init(opts) do
    Process.flag(:trap_exit, true)
    request_timeout = Keyword.get(opts, :request_timeout, @default_request_timeout)

    case Keyword.get(opts, :transport) do
      {mock_mod, mock_opts} when is_atom(mock_mod) ->
        case mock_mod.init(mock_opts) do
          {:ok, mock_state} ->
            {:ok,
             %__MODULE__{
               transport_kind: :mock,
               mock_mod: mock_mod,
               mock_state: mock_state,
               request_timeout: request_timeout
             }}

          {:error, reason} ->
            {:stop, reason}
        end

      nil ->
        open_os_port(opts, request_timeout)
    end
  end

  @impl true
  def handle_call({:rpc, op, frame_builder, timeout}, _from, %__MODULE__{} = state) do
    req_id = state.next_req_id
    next_id = if req_id == 0xFFFFFFFF, do: 1, else: req_id + 1
    state = %{state | next_req_id: next_id}
    frame = frame_builder.(req_id)
    effective_timeout = if timeout == :default, do: state.request_timeout, else: timeout

    case dispatch(state, op, req_id, frame, effective_timeout) do
      {:ok, result, new_state} ->
        {:reply, {:ok, result}, new_state}

      {:error, {:port_exited, _} = reason, new_state} ->
        {:stop, reason, {:error, reason}, new_state}

      {:error, :timeout, new_state} ->
        # A timed-out NPU call leaves the port stream desynchronized; stop cleanly so a supervisor restarts it.
        {:stop, :port_timeout, {:error, :timeout}, new_state}

      {:error, reason, new_state} ->
        {:reply, {:error, reason}, new_state}
    end
  end

  @impl true
  def handle_info({port, {:exit_status, status}}, %__MODULE__{port: port} = state) do
    {:stop, {:port_exited, status}, %{state | port: nil}}
  end

  def handle_info({:EXIT, port, reason}, %__MODULE__{port: port} = state) do
    {:stop, {:port_exited, reason}, %{state | port: nil}}
  end

  def handle_info(_msg, state) do
    {:noreply, state}
  end

  @impl true
  def terminate(_reason, %__MODULE__{transport_kind: :port, port: port}) when is_port(port) do
    try do
      frame = Protocol.encode_shutdown(0)
      Port.command(port, frame)

      receive do
        {^port, {:data, _}} -> :ok
        {^port, {:exit_status, _}} -> :ok
      after
        @shutdown_timeout -> :ok
      end

      if Port.info(port) != nil do
        Port.close(port)
      end
    catch
      :error, _ -> :ok
    end

    :ok
  end

  def terminate(_reason, %__MODULE__{transport_kind: :mock, mock_mod: mod, mock_state: ms}) do
    if function_exported?(mod, :terminate, 1) do
      mod.terminate(ms)
    end

    :ok
  end

  def terminate(_reason, _state), do: :ok

  # Transport helpers

  defp open_os_port(opts, request_timeout) do
    exe = Keyword.get(opts, :port_executable, default_port_executable())

    if not File.regular?(exe) do
      {:stop, {:port_executable_not_found, exe}}
    else
      args = build_port_args(opts)

      port =
        Port.open({:spawn_executable, exe}, [
          :binary,
          {:packet, 4},
          :exit_status,
          :use_stdio,
          {:args, args}
        ])

      {:ok,
       %__MODULE__{
         transport_kind: :port,
         port: port,
         request_timeout: request_timeout
       }}
    end
  end

  defp build_port_args(opts) do
    args =
      case Keyword.get(opts, :library_path) do
        path when is_binary(path) and byte_size(path) > 0 ->
          ["--library-path", path]

        _ ->
          []
      end

    if Keyword.get(opts, :verbose, false) do
      args ++ ["--verbose"]
    else
      args
    end
  end

  defp dispatch(%__MODULE__{transport_kind: :mock} = state, op, req_id, frame, _timeout) do
    case state.mock_mod.handle_frame(frame, state.mock_state) do
      {:reply, response_frame, new_mock_state} ->
        decode_and_match(op, req_id, response_frame, %{state | mock_state: new_mock_state})

      {:crash, status, new_mock_state} ->
        {:error, {:port_exited, status}, %{state | mock_state: new_mock_state}}

      {:timeout, new_mock_state} ->
        {:error, :timeout, %{state | mock_state: new_mock_state}}
    end
  end

  defp dispatch(%__MODULE__{transport_kind: :port, port: nil} = state, _op, _req_id, _frame, _tmo) do
    {:error, {:port_exited, :closed}, state}
  end

  defp dispatch(
         %__MODULE__{transport_kind: :port, port: port} = state,
         op,
         req_id,
         frame,
         timeout
       ) do
    Port.command(port, frame)

    receive do
      {^port, {:data, response_frame}} ->
        decode_and_match(op, req_id, response_frame, state)

      {^port, {:exit_status, status}} ->
        {:error, {:port_exited, status}, %{state | port: nil}}

      {:EXIT, ^port, reason} ->
        {:error, {:port_exited, reason}, %{state | port: nil}}
    after
      timeout ->
        {:error, :timeout, state}
    end
  end

  defp decode_and_match(op, req_id, response_frame, state) do
    case Protocol.decode_response(op, response_frame) do
      {:ok, ^req_id, value} ->
        {:ok, value, state}

      {:error, ^req_id, reason} ->
        {:error, reason, state}

      {:ok, other_id, _value} ->
        {:error, {:req_id_mismatch, expected: req_id, actual: other_id}, state}

      {:error, other_id, _reason} when other_id != req_id ->
        {:error, {:req_id_mismatch, expected: req_id, actual: other_id}, state}

      {:error, _id, reason} ->
        {:error, reason, state}
    end
  end

  defp call_timeout(:infinity), do: :infinity
  defp call_timeout(:default), do: @default_request_timeout + 5_000
  defp call_timeout(ms) when is_integer(ms) and ms > 0, do: ms + 5_000

  @doc false
  @spec driver_info(GenServer.server(), timeout()) :: {:ok, DriverInfo.t()} | {:error, term()}
  def driver_info(server, timeout \\ :default) do
    call_op(server, :driver_info, &Protocol.encode_driver_info/1, timeout)
  end

  @doc false
  @spec load_network(GenServer.server(), binary(), keyword()) ::
          {:ok, Network.t()} | {:error, term()}
  def load_network(server, nbg_binary, opts \\ []) when is_binary(nbg_binary) do
    timeout_ms = Keyword.get(opts, :timeout_ms, 0)
    device_index = Keyword.get(opts, :device_index, nil)
    call_tmo = Keyword.get(opts, :call_timeout, :default)

    call_op(
      server,
      :load_network_memory,
      fn req_id ->
        Protocol.encode_load_network_memory(req_id, nbg_binary, timeout_ms, device_index)
      end,
      call_tmo
    )
  end

  @doc false
  @spec load_network_file(GenServer.server(), String.t(), keyword()) ::
          {:ok, Network.t()} | {:error, term()}
  def load_network_file(server, path, opts \\ []) when is_binary(path) do
    timeout_ms = Keyword.get(opts, :timeout_ms, 0)
    device_index = Keyword.get(opts, :device_index, nil)
    call_tmo = Keyword.get(opts, :call_timeout, :default)

    case Protocol.encode_load_network_file(0, path, timeout_ms, device_index) do
      {:ok, _} ->
        call_op(
          server,
          :load_network_file,
          fn req_id ->
            {:ok, frame} =
              Protocol.encode_load_network_file(req_id, path, timeout_ms, device_index)

            frame
          end,
          call_tmo
        )

      {:error, reason} ->
        {:error, reason}
    end
  end

  @doc false
  @spec infer_with_stats(GenServer.server(), pos_integer(), [binary()], timeout()) ::
          {:ok, InferenceResult.t()} | {:error, term()}
  def infer_with_stats(server, network_id, inputs, timeout \\ :default) do
    call_op(
      server,
      :infer,
      fn req_id -> Protocol.encode_infer(req_id, network_id, inputs) end,
      timeout
    )
  end
end
