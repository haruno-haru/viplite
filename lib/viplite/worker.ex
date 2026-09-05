defmodule Viplite.Worker do
  @moduledoc """
  Supervised `GenServer` owning an isolated `viplite_port` OS worker process.

  All calls into the closed-source VeriSilicon VIPLite runtime execute inside the
  external OS process, preventing vendor faults from crashing the BEAM VM and allowing
  standard OTP supervision to restart the worker cleanly.
  """

  use GenServer

  import Bitwise

  alias Viplite.{DriverInfo, Error, InferenceResult, Network, Protocol}

  @default_request_timeout 30_000
  @shutdown_timeout 2_000
  @sigterm_wait_ms 200
  @sigkill_wait_ms 50

  @type call_timeout :: :default | timeout()

  @type model_spec ::
          String.t()
          | {String.t(), keyword()}
          | {:binary, binary()}
          | {:binary, binary(), keyword()}

  @type option ::
          {:name, GenServer.name()}
          | {:library_path, String.t() | nil}
          | {:verbose, boolean()}
          | {:port_executable, String.t()}
          | {:request_timeout, timeout()}
          | {:models, [{atom(), model_spec()}] | %{optional(atom()) => model_spec()}}
          | {:transport, {module(), term()}}

  defstruct [
    :transport_kind,
    :worker_ref,
    :port,
    :os_pid,
    :fd_listen_sock,
    :fd_select_ref,
    :fd_sock,
    :fd_sock_path,
    :fd_sock_dir,
    :mock_mod,
    :mock_state,
    :request_timeout,
    models: %{},
    next_req_id: 1
  ]

  @doc """
  Starts a linked `Viplite.Worker` process.

  ## Options

    * `:name` - Optional `GenServer` registration name.
    * `:library_path` - Path to `libNBGlinker.so` / `libVIPlite.so` or a directory containing it.
    * `:verbose` - When `true`, routes vendor library stdout messages to stderr (default `false`).
    * `:port_executable` - Override path to the compiled `viplite_port` executable.
    * `:request_timeout` - Default RPC timeout in milliseconds or `:infinity` (default `30_000`).
    * `:models` - Optional keyword list or map of declarative models to load automatically on
      startup and reload automatically after supervisor restarts, e.g.
      `[yolo: "/opt/models/yolo.nb", cls: {"/opt/models/cls.nb", hw_timeout: 5_000}]`.
    * `:transport` - Optional `{module, opts}` mock transport for unit testing.
  """
  @spec start_link([option()]) :: GenServer.on_start()
  def start_link(opts \\ []) when is_list(opts) do
    {gen_opts, worker_opts} = Keyword.split(opts, [:name])
    GenServer.start_link(__MODULE__, worker_opts, gen_opts)
  end

  @doc false
  @spec start([option()]) :: GenServer.on_start()
  def start(opts \\ []) when is_list(opts) do
    {gen_opts, worker_opts} = Keyword.split(opts, [:name])
    GenServer.start(__MODULE__, worker_opts, gen_opts)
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
  @spec call_models(GenServer.server(), call_timeout()) ::
          {:ok, %{optional(atom()) => Network.t()}} | {:error, Error.t()}
  def call_models(server, timeout \\ :default) do
    GenServer.call(server, :models, call_timeout(timeout))
  end

  @doc false
  @spec call_op(GenServer.server(), Protocol.op(), term(), term(), call_timeout()) ::
          {:ok, term()} | {:error, Error.t()}
  def call_op(server, op, target, payload_spec, timeout \\ :default) do
    deadline_ms = compute_deadline_ms(timeout)

    GenServer.call(
      server,
      {:rpc, op, target, payload_spec, timeout, deadline_ms},
      call_timeout(timeout)
    )
  end

  @doc false
  @spec driver_info(GenServer.server(), call_timeout()) ::
          {:ok, DriverInfo.t()} | {:error, Error.t()}
  def driver_info(server, timeout \\ :default) do
    call_op(server, :driver_info, :none, :empty, timeout)
  end

  @doc false
  @spec load_network(
          GenServer.server(),
          binary(),
          non_neg_integer(),
          non_neg_integer() | nil,
          call_timeout()
        ) ::
          {:ok, Network.t()} | {:error, Error.t()}
  def load_network(server, nbg_binary, hw_timeout, device_index, timeout) do
    call_op(
      server,
      :load_network_memory,
      :none,
      {:load_memory, nbg_binary, hw_timeout, device_index},
      timeout
    )
  end

  @doc false
  @spec load_network_file(
          GenServer.server(),
          String.t(),
          non_neg_integer(),
          non_neg_integer() | nil,
          call_timeout()
        ) :: {:ok, Network.t()} | {:error, Error.t()}
  def load_network_file(server, path, hw_timeout, device_index, timeout) do
    call_op(
      server,
      :load_network_file,
      :none,
      {:load_file, path, hw_timeout, device_index},
      timeout
    )
  end

  @doc false
  @spec infer_with_stats(GenServer.server(), term(), term(), call_timeout()) ::
          {:ok, InferenceResult.t()} | {:error, Error.t()}
  def infer_with_stats(server, target, inputs_spec, timeout) do
    call_op(server, :infer, target, inputs_spec, timeout)
  end

  @doc false
  @spec infer_dmabuf(GenServer.server(), term(), term(), term(), call_timeout()) ::
          {:ok, InferenceResult.t()} | {:error, Error.t()}
  def infer_dmabuf(server, target, inputs_spec, outputs_spec, timeout) do
    call_op(server, :infer_dmabuf, target, {:dmabuf, inputs_spec, outputs_spec}, timeout)
  end

  # GenServer callbacks

  @impl true
  def init(opts) do
    Process.flag(:trap_exit, true)

    with {:ok, request_timeout} <-
           validate_request_timeout(Keyword.get(opts, :request_timeout, @default_request_timeout)),
         {:ok, declared_models} <- parse_declared_models(Keyword.get(opts, :models, [])),
         {:ok, state} <- init_transport(opts, request_timeout),
         {:ok, state} <- load_declared_models(state, declared_models) do
      {:ok, state}
    else
      {:error, reason, %__MODULE__{} = state} ->
        cleanup_resources(:init_failed, state)
        {:stop, reason}

      {:error, reason} ->
        {:stop, reason}
    end
  end

  @impl true
  def handle_call(:models, _from, %__MODULE__{} = state) do
    {:reply, {:ok, state.models}, state}
  end

  def handle_call(
        {:rpc, op, target, payload_spec, timeout, deadline_ms},
        _from,
        %__MODULE__{} = state
      ) do
    case compute_effective_timeout(timeout, deadline_ms, state.request_timeout) do
      :expired ->
        {:reply, {:error, Error.new(:timeout, nil, "Request deadline expired before dispatch")},
         state}

      {:ok, effective_timeout} ->
        handle_rpc(op, target, payload_spec, effective_timeout, state)
    end
  end

  @impl true
  def handle_info({port, {:exit_status, status}}, %__MODULE__{port: port} = state) do
    {:stop, {:port_exited, status}, %{state | port: nil}}
  end

  def handle_info({:EXIT, port, reason}, %__MODULE__{port: port} = state) do
    {:stop, {:port_exited, reason}, %{state | port: nil}}
  end

  def handle_info(
        {:"$socket", listen_sock, :select, select_ref},
        %__MODULE__{fd_listen_sock: listen_sock, fd_select_ref: select_ref} = state
      ) do
    {:noreply, accept_fd_socket_nowait(state)}
  end

  def handle_info(_msg, state) do
    {:noreply, state}
  end

  @impl true
  def terminate(reason, %__MODULE__{} = state) do
    cleanup_resources(reason, state)
    :ok
  end

  # RPC execution

  defp handle_rpc(op, target, payload_spec, effective_timeout, state) do
    with {:ok, target_id, target_net} <- resolve_target(target, state),
         {:ok, frame_fn, dmabuf_fds} <- build_payload(op, target_id, target_net, payload_spec) do
      {req_id, state} = next_req_id(state)
      frame = frame_fn.(req_id)

      case maybe_send_dmabuf_fds(state, op, req_id, dmabuf_fds, effective_timeout) do
        {:ok, state} ->
          case dispatch(state, op, req_id, frame, effective_timeout) do
            {:ok, result, new_state} ->
              {result, new_state} = postprocess_result(op, target_id, result, new_state)
              {:reply, {:ok, result}, new_state}

            {:error, %Error{reason: {:port_exited, _} = stop_reason} = err, new_state} ->
              {:stop, stop_reason, {:error, err}, new_state}

            {:error, %Error{reason: :timeout} = err, new_state} ->
              # A timed-out NPU call leaves the port stream desynchronized; stop so supervisor restarts it.
              {:stop, :port_timeout, {:error, err}, new_state}

            {:error, %Error{reason: {:req_id_mismatch, _} = stop_reason} = err, new_state} ->
              {:stop, stop_reason, {:error, err}, new_state}

            {:error, %Error{reason: :malformed_response} = err, new_state} ->
              {:stop, :malformed_response, {:error, err}, new_state}

            {:error, %Error{} = err, new_state} ->
              {:reply, {:error, err}, new_state}
          end

        {:error, %Error{} = err, new_state} ->
          {:reply, {:error, err}, new_state}
      end
    else
      {:error, %Error{} = err} ->
        {:reply, {:error, err}, state}
    end
  end

  defp postprocess_result(op, _target_id, %Network{} = net, state)
       when op in [:load_network_memory, :load_network_file, :network_info] do
    {%{net | worker_ref: state.worker_ref}, state}
  end

  defp postprocess_result(:unload_network, unloaded_id, :ok, state) do
    models =
      state.models
      |> Enum.reject(fn {_name, net} -> net.id == unloaded_id end)
      |> Map.new()

    {:ok, %{state | models: models}}
  end

  defp postprocess_result(_op, _target_id, result, state), do: {result, state}

  defp resolve_target(:none, _state), do: {:ok, nil, nil}

  defp resolve_target({:id, id, nil}, _state), do: {:ok, id, nil}

  defp resolve_target({:id, id, expected_ref}, %__MODULE__{worker_ref: worker_ref}) do
    if expected_ref == worker_ref do
      {:ok, id, nil}
    else
      {:error,
       Error.new(:stale_network, nil, "Network handle belongs to a previous worker instance")}
    end
  end

  defp resolve_target({:model, model_name}, %__MODULE__{models: models}) do
    case Map.fetch(models, model_name) do
      {:ok, %Network{id: id} = net} ->
        {:ok, id, net}

      :error ->
        {:error, Error.new(:model_not_found, nil, "Unknown named model #{inspect(model_name)}")}
    end
  end

  defp build_payload(:ping, _id, _net, :empty) do
    {:ok, &Protocol.encode_ping/1, []}
  end

  defp build_payload(:driver_info, _id, _net, :empty) do
    {:ok, &Protocol.encode_driver_info/1, []}
  end

  defp build_payload(:load_network_memory, _id, _net, {:load_memory, nbg, hw_tmo, dev_idx}) do
    {:ok, fn req_id -> Protocol.encode_load_network_memory(req_id, nbg, hw_tmo, dev_idx) end, []}
  end

  defp build_payload(:load_network_file, _id, _net, {:load_file, path, hw_tmo, dev_idx}) do
    case Protocol.encode_load_network_file(0, path, hw_tmo, dev_idx) do
      {:ok, _} ->
        {:ok,
         fn req_id ->
           {:ok, frame} = Protocol.encode_load_network_file(req_id, path, hw_tmo, dev_idx)
           frame
         end, []}

      {:error, %Error{} = err} ->
        {:error, err}
    end
  end

  defp build_payload(:network_info, id, _net, :empty) do
    {:ok, fn req_id -> Protocol.encode_network_info(req_id, id) end, []}
  end

  defp build_payload(:unload_network, id, _net, :empty) do
    {:ok, fn req_id -> Protocol.encode_unload_network(req_id, id) end, []}
  end

  defp build_payload(:infer, id, _net, {:binaries, bins}) do
    {:ok, fn req_id -> Protocol.encode_infer(req_id, id, bins) end, []}
  end

  defp build_payload(:infer, id, %Network{} = net, {:named_binaries, input_map}) do
    with {:ok, bins} <- resolve_named_inputs(input_map, net),
         :ok <- validate_infer_bins_against_net(bins, net) do
      {:ok, fn req_id -> Protocol.encode_infer(req_id, id, bins) end, []}
    end
  end

  defp build_payload(:infer_dmabuf, id, net, {:dmabuf, in_spec, out_spec}) do
    with {:ok, norm_in} <- resolve_dmabuf_inputs(in_spec, net),
         {:ok, norm_out} <- resolve_dmabuf_outputs(out_spec, net),
         :ok <- validate_dmabuf_sizes(norm_in, norm_out, net) do
      fds = Protocol.extract_dmabuf_fds(norm_in, norm_out)

      if length(fds) > Protocol.max_dmabuf_fds() do
        {:error,
         Error.new(
           :invalid_dmabuf_descriptors,
           nil,
           "DMA-BUF fd count exceeds maximum (#{Protocol.max_dmabuf_fds()})"
         )}
      else
        {:ok, fn req_id -> Protocol.encode_infer_dmabuf(req_id, id, norm_in, norm_out) end, fds}
      end
    end
  end

  defp resolve_named_inputs(input_map, %Network{inputs: specs}) do
    expected_names = MapSet.new(specs, & &1.name)
    provided_names = MapSet.new(Map.keys(input_map))

    if expected_names != provided_names do
      {:error,
       Error.new(
         :invalid_inputs,
         nil,
         "Input map keys #{inspect(Map.keys(input_map))} do not match network inputs #{inspect(Enum.map(specs, & &1.name))}"
       )}
    else
      {:ok, Enum.map(specs, fn spec -> Map.fetch!(input_map, spec.name) end)}
    end
  end

  defp validate_infer_bins_against_net(bins, %Network{inputs: specs}) do
    if length(bins) != length(specs) do
      {:error,
       Error.new(
         :invalid_input_count,
         nil,
         "Expected #{length(specs)} inputs, got #{length(bins)}"
       )}
    else
      Enum.zip(bins, specs)
      |> Enum.reduce_while(:ok, fn {bin, spec}, :ok ->
        if byte_size(bin) == spec.byte_size do
          {:cont, :ok}
        else
          {:halt,
           {:error,
            Error.new(
              :invalid_input_size,
              nil,
              "Input #{spec.index} (#{spec.name}) expected #{spec.byte_size} bytes, got #{byte_size(bin)}"
            )}}
        end
      end)
    end
  end

  defp resolve_dmabuf_inputs({:list, list}, _net), do: {:ok, list}

  defp resolve_dmabuf_inputs({:map, map}, %Network{inputs: specs}) do
    expected_names = MapSet.new(specs, & &1.name)
    provided_names = MapSet.new(Map.keys(map))

    if expected_names != provided_names do
      {:error,
       Error.new(
         :invalid_inputs,
         nil,
         "Input map keys #{inspect(Map.keys(map))} do not match network inputs #{inspect(Enum.map(specs, & &1.name))}"
       )}
    else
      {:ok, Enum.map(specs, fn spec -> Map.fetch!(map, spec.name) end)}
    end
  end

  defp resolve_dmabuf_outputs({:list, list}, _net), do: {:ok, list}

  defp resolve_dmabuf_outputs({:map, map}, %Network{outputs: specs}) do
    expected_names = MapSet.new(specs, & &1.name)
    provided_names = MapSet.new(Map.keys(map))

    if expected_names != provided_names do
      {:error,
       Error.new(
         :invalid_outputs,
         nil,
         "Output map keys #{inspect(Map.keys(map))} do not match network outputs #{inspect(Enum.map(specs, & &1.name))}"
       )}
    else
      {:ok, Enum.map(specs, fn spec -> Map.fetch!(map, spec.name) end)}
    end
  end

  defp validate_dmabuf_sizes(_inputs, _outputs, nil), do: :ok

  defp validate_dmabuf_sizes(inputs, outputs, %Network{inputs: in_specs, outputs: out_specs}) do
    cond do
      length(inputs) != length(in_specs) ->
        {:error,
         Error.new(
           :invalid_input_count,
           nil,
           "Expected #{length(in_specs)} inputs, got #{length(inputs)}"
         )}

      length(outputs) != length(out_specs) ->
        {:error,
         Error.new(
           :invalid_outputs,
           nil,
           "Expected #{length(out_specs)} outputs, got #{length(outputs)}"
         )}

      true ->
        with :ok <- validate_dmabuf_input_sizes(inputs, in_specs) do
          validate_dmabuf_output_sizes(outputs, out_specs)
        end
    end
  end

  defp validate_dmabuf_input_sizes(inputs, specs) do
    Enum.zip(inputs, specs)
    |> Enum.reduce_while(:ok, fn
      {{:binary, bin}, spec}, :ok ->
        if byte_size(bin) == spec.byte_size do
          {:cont, :ok}
        else
          {:halt,
           {:error,
            Error.new(
              :invalid_input_size,
              nil,
              "Input #{spec.index} (#{spec.name}) expected #{spec.byte_size} bytes, got #{byte_size(bin)}"
            )}}
        end

      {{:dmabuf, _fd, sz}, spec}, :ok ->
        if sz >= spec.byte_size do
          {:cont, :ok}
        else
          {:halt,
           {:error,
            Error.new(
              :invalid_input_size,
              nil,
              "Input #{spec.index} (#{spec.name}) DMA-BUF size #{sz} is smaller than required #{spec.byte_size} bytes"
            )}}
        end
    end)
  end

  defp validate_dmabuf_output_sizes(outputs, specs) do
    Enum.zip(outputs, specs)
    |> Enum.reduce_while(:ok, fn
      {:binary, _spec}, :ok ->
        {:cont, :ok}

      {{:dmabuf, _fd, sz}, spec}, :ok ->
        if sz >= spec.byte_size do
          {:cont, :ok}
        else
          {:halt,
           {:error,
            Error.new(
              :invalid_outputs,
              nil,
              "Output #{spec.index} (#{spec.name}) DMA-BUF size #{sz} is smaller than required #{spec.byte_size} bytes"
            )}}
        end
    end)
  end

  # Transport initialization & declarative models

  defp init_transport(opts, request_timeout) do
    worker_ref = make_ref()

    case Keyword.get(opts, :transport) do
      {mock_mod, mock_opts} when is_atom(mock_mod) ->
        case mock_mod.init(mock_opts) do
          {:ok, mock_state} ->
            {:ok,
             %__MODULE__{
               transport_kind: :mock,
               worker_ref: worker_ref,
               mock_mod: mock_mod,
               mock_state: mock_state,
               request_timeout: request_timeout
             }}

          {:error, reason} ->
            {:error, reason}
        end

      nil ->
        open_os_port(opts, request_timeout, worker_ref)

      other ->
        {:error, {:invalid_transport, other}}
    end
  end

  defp open_os_port(opts, request_timeout, worker_ref) do
    exe = Keyword.get(opts, :port_executable, default_port_executable())

    case File.stat(exe) do
      {:ok, %File.Stat{type: :regular, mode: mode}} when (mode &&& 0o111) != 0 ->
        {fd_state, extra_args} = maybe_setup_fd_listener()
        args = build_port_args(opts) ++ extra_args
        env_opt = build_port_env_opt(opts)

        port_opts =
          [
            :binary,
            {:packet, 4},
            :exit_status,
            :use_stdio,
            {:args, args}
          ] ++ env_opt

        port = Port.open({:spawn_executable, exe}, port_opts)

        os_pid =
          case Port.info(port, :os_pid) do
            {:os_pid, pid} when is_integer(pid) -> pid
            _ -> nil
          end

        state = %__MODULE__{
          transport_kind: :port,
          worker_ref: worker_ref,
          port: port,
          os_pid: os_pid,
          fd_listen_sock: fd_state.listen_sock,
          fd_select_ref: fd_state.select_ref,
          fd_sock: fd_state.fd_sock,
          fd_sock_path: fd_state.sock_path,
          fd_sock_dir: fd_state.sock_dir,
          request_timeout: request_timeout
        }

        {:ok, state}

      {:ok, %File.Stat{type: :regular}} ->
        {:error, {:port_executable_not_executable, exe}}

      _ ->
        {:error, {:port_executable_not_found, exe}}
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

  defp build_port_env_opt(opts) do
    case Keyword.get(opts, :library_path) do
      path when is_binary(path) and byte_size(path) > 0 ->
        dir =
          cond do
            File.dir?(path) -> path
            String.contains?(path, "/") -> Path.dirname(path)
            true -> nil
          end

        if is_binary(dir) and dir != "." do
          ld_val =
            case System.get_env("LD_LIBRARY_PATH") do
              nil -> dir
              "" -> dir
              existing -> dir <> ":" <> existing
            end

          [{:env, [{~c"LD_LIBRARY_PATH", String.to_charlist(ld_val)}]}]
        else
          []
        end

      _ ->
        []
    end
  end

  defp maybe_setup_fd_listener do
    empty = %{listen_sock: nil, select_ref: nil, fd_sock: nil, sock_path: nil, sock_dir: nil}

    if :os.type() == {:unix, :linux} do
      base_tmp =
        case System.tmp_dir() do
          dir when is_binary(dir) and byte_size(dir) <= 64 -> dir
          _ -> "/tmp"
        end

      unique = "#{:os.getpid()}_#{System.unique_integer([:positive, :monotonic])}"
      sock_dir = Path.join(base_tmp, "vl_#{unique}")
      sock_path = Path.join(sock_dir, "s")

      with :ok <- File.mkdir_p(sock_dir),
           :ok <- File.chmod(sock_dir, 0o700),
           {:ok, listen} <- :socket.open(:local, :seqpacket, :default),
           :ok <- :socket.bind(listen, %{family: :local, path: sock_path}),
           :ok <- File.chmod(sock_path, 0o600),
           :ok <- :socket.listen(listen, 1) do
        case :socket.accept(listen, :nowait) do
          {:ok, fd_sock} ->
            safe_close_socket(listen)
            safe_remove_sock_files(sock_path, sock_dir)
            {%{empty | fd_sock: fd_sock}, ["--fd-socket", sock_path]}

          {:select, {:select_info, :accept, select_ref}} ->
            {%{
               empty
               | listen_sock: listen,
                 select_ref: select_ref,
                 sock_path: sock_path,
                 sock_dir: sock_dir
             }, ["--fd-socket", sock_path]}

          {:error, _} ->
            safe_close_socket(listen)
            safe_remove_sock_files(sock_path, sock_dir)
            {empty, []}
        end
      else
        _ ->
          safe_remove_sock_files(sock_path, sock_dir)
          {empty, []}
      end
    else
      {empty, []}
    end
  end

  defp accept_fd_socket_nowait(%__MODULE__{fd_listen_sock: listen} = state)
       when not is_nil(listen) do
    case :socket.accept(listen, :nowait) do
      {:ok, fd_sock} ->
        safe_close_socket(listen)
        safe_remove_sock_files(state.fd_sock_path, state.fd_sock_dir)

        %{
          state
          | fd_sock: fd_sock,
            fd_listen_sock: nil,
            fd_select_ref: nil,
            fd_sock_path: nil,
            fd_sock_dir: nil
        }

      {:select, {:select_info, :accept, new_ref}} ->
        %{state | fd_select_ref: new_ref}

      {:error, _} ->
        safe_close_socket(listen)
        safe_remove_sock_files(state.fd_sock_path, state.fd_sock_dir)

        %{
          state
          | fd_listen_sock: nil,
            fd_select_ref: nil,
            fd_sock_path: nil,
            fd_sock_dir: nil
        }
    end
  end

  defp accept_fd_socket_nowait(state), do: state

  defp ensure_fd_sock_ready(%__MODULE__{fd_sock: fd_sock} = state, _timeout)
       when not is_nil(fd_sock) do
    {:ok, state}
  end

  defp ensure_fd_sock_ready(%__MODULE__{fd_listen_sock: listen} = state, timeout)
       when not is_nil(listen) do
    wait_ms =
      case timeout do
        :infinity -> 2_000
        ms when is_integer(ms) -> min(ms, 2_000)
      end

    case :socket.accept(listen, wait_ms) do
      {:ok, fd_sock} ->
        safe_close_socket(listen)
        safe_remove_sock_files(state.fd_sock_path, state.fd_sock_dir)

        {:ok,
         %{
           state
           | fd_sock: fd_sock,
             fd_listen_sock: nil,
             fd_select_ref: nil,
             fd_sock_path: nil,
             fd_sock_dir: nil
         }}

      {:error, reason} ->
        {:error,
         Error.new(
           :not_supported,
           nil,
           "DMA-BUF fd socket is not connected (#{inspect(reason)})"
         ), state}
    end
  end

  defp ensure_fd_sock_ready(state, _timeout) do
    {:error, Error.new(:not_supported, nil, "DMA-BUF inference is only supported on Linux"),
     state}
  end

  defp maybe_send_dmabuf_fds(state, :infer_dmabuf, _req_id, [], _timeout), do: {:ok, state}

  defp maybe_send_dmabuf_fds(
         %__MODULE__{transport_kind: :mock} = state,
         :infer_dmabuf,
         _req_id,
         _fds,
         _timeout
       ) do
    {:ok, state}
  end

  defp maybe_send_dmabuf_fds(
         %__MODULE__{transport_kind: :port} = state,
         :infer_dmabuf,
         req_id,
         fds,
         timeout
       ) do
    with {:ok, state} <- ensure_fd_sock_ready(state, timeout) do
      fd_bytes = for fd <- fds, into: <<>>, do: <<fd::native-signed-32>>

      msg = %{
        iov: [<<req_id::unsigned-big-32>>],
        ctrl: [%{level: :socket, type: :rights, data: fd_bytes}]
      }

      case :socket.sendmsg(state.fd_sock, msg) do
        :ok ->
          {:ok, state}

        {:error, reason} ->
          {:error,
           Error.new(:dmabuf_failed, nil, "SCM_RIGHTS sendmsg failed: #{inspect(reason)}"), state}
      end
    end
  end

  defp maybe_send_dmabuf_fds(state, _op, _req_id, _fds, _timeout), do: {:ok, state}

  defp parse_declared_models(models) when is_list(models) or is_map(models) do
    Enum.reduce_while(models, {:ok, []}, fn
      {name, spec}, {:ok, acc} when is_atom(name) and name not in [nil, true, false] ->
        case normalize_model_spec(spec) do
          {:ok, normalized} -> {:cont, {:ok, [{name, normalized} | acc]}}
          {:error, reason} -> {:halt, {:error, {:invalid_model_spec, name, reason}}}
        end

      other, _ ->
        {:halt, {:error, {:invalid_models_option, other}}}
    end)
    |> case do
      {:ok, list} -> {:ok, Enum.reverse(list)}
      error -> error
    end
  end

  defp parse_declared_models(other), do: {:error, {:invalid_models_option, other}}

  defp normalize_model_spec(path) when is_binary(path) do
    normalize_model_spec({path, []})
  end

  defp normalize_model_spec({path, opts}) when is_binary(path) and is_list(opts) do
    with {:ok, hw_tmo, dev_idx} <- parse_load_model_opts(opts) do
      {:ok, {:file, path, hw_tmo, dev_idx}}
    end
  end

  defp normalize_model_spec({:binary, nbg}) when is_binary(nbg) do
    normalize_model_spec({:binary, nbg, []})
  end

  defp normalize_model_spec({:binary, nbg, opts}) when is_binary(nbg) and is_list(opts) do
    with {:ok, hw_tmo, dev_idx} <- parse_load_model_opts(opts) do
      {:ok, {:memory, nbg, hw_tmo, dev_idx}}
    end
  end

  defp normalize_model_spec(other), do: {:error, other}

  defp parse_load_model_opts(opts) do
    hw_tmo = Keyword.get(opts, :hw_timeout, Keyword.get(opts, :timeout_ms, 0))
    dev_idx = Keyword.get(opts, :device_index, nil)

    cond do
      not (is_integer(hw_tmo) and hw_tmo >= 0 and hw_tmo <= 0xFFFFFFFF) ->
        {:error, {:invalid_hw_timeout, hw_tmo}}

      not (is_nil(dev_idx) or (is_integer(dev_idx) and dev_idx >= 0 and dev_idx <= 0xFFFFFFFE)) ->
        {:error, {:invalid_device_index, dev_idx}}

      true ->
        {:ok, hw_tmo, dev_idx}
    end
  end

  defp load_declared_models(state, []), do: {:ok, state}

  defp load_declared_models(state, declared_models) do
    Enum.reduce_while(declared_models, {:ok, state}, fn {name, spec}, {:ok, acc_state} ->
      {op, frame_res} =
        case spec do
          {:file, path, hw_tmo, dev_idx} ->
            {:load_network_file,
             fn req_id -> Protocol.encode_load_network_file(req_id, path, hw_tmo, dev_idx) end}

          {:memory, nbg, hw_tmo, dev_idx} ->
            {:load_network_memory,
             fn req_id ->
               {:ok, Protocol.encode_load_network_memory(req_id, nbg, hw_tmo, dev_idx)}
             end}
        end

      {req_id, acc_state} = next_req_id(acc_state)

      case frame_res.(req_id) do
        {:ok, frame} ->
          case dispatch(acc_state, op, req_id, frame, acc_state.request_timeout) do
            {:ok, %Network{} = net, next_state} ->
              stamped = %{net | worker_ref: next_state.worker_ref}
              models = Map.put(next_state.models, name, stamped)
              {:cont, {:ok, %{next_state | models: models}}}

            {:error, %Error{} = err, next_state} ->
              {:halt, {:error, {:model_load_failed, name, err}, next_state}}
          end

        {:error, %Error{} = err} ->
          {:halt, {:error, {:model_load_failed, name, err}, acc_state}}
      end
    end)
  end

  # Transport dispatch

  defp dispatch(%__MODULE__{transport_kind: :mock} = state, op, req_id, frame, _timeout) do
    binary_frame = IO.iodata_to_binary(frame)

    case state.mock_mod.handle_frame(binary_frame, state.mock_state) do
      {:reply, response_frame, new_mock_state} ->
        decode_and_match(op, req_id, response_frame, %{state | mock_state: new_mock_state})

      {:crash, status, new_mock_state} ->
        {:error, Error.new({:port_exited, status}), %{state | mock_state: new_mock_state}}

      {:timeout, new_mock_state} ->
        {:error, Error.new(:timeout), %{state | mock_state: new_mock_state}}
    end
  end

  defp dispatch(%__MODULE__{transport_kind: :port, port: nil} = state, _op, _req_id, _frame, _tmo) do
    {:error, Error.new({:port_exited, :closed}), state}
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
        {:error, Error.new({:port_exited, status}), %{state | port: nil}}

      {:EXIT, ^port, reason} ->
        {:error, Error.new({:port_exited, reason}), %{state | port: nil}}
    after
      timeout ->
        {:error, Error.new(:timeout), state}
    end
  end

  defp decode_and_match(op, req_id, response_frame, state) do
    case Protocol.decode_response(op, response_frame) do
      {:ok, ^req_id, value} ->
        {:ok, value, state}

      {:error, ^req_id, %Error{} = err} ->
        {:error, err, state}

      {:ok, other_id, _value} ->
        {:error, Error.new({:req_id_mismatch, expected: req_id, actual: other_id}), state}

      {:error, other_id, _err} when not is_nil(other_id) and other_id != req_id ->
        {:error, Error.new({:req_id_mismatch, expected: req_id, actual: other_id}), state}

      {:error, _id, %Error{} = err} ->
        {:error, err, state}
    end
  end

  # Cleanup & process termination

  defp cleanup_resources(reason, %__MODULE__{transport_kind: :port} = state) do
    if is_port(state.port) do
      if hard_shutdown_reason?(reason) do
        hard_terminate_port(state.port, state.os_pid)
      else
        graceful_terminate_port(state.port, state.os_pid)
      end
    end

    safe_close_socket(state.fd_sock)
    safe_close_socket(state.fd_listen_sock)
    safe_remove_sock_files(state.fd_sock_path, state.fd_sock_dir)
    :ok
  end

  defp cleanup_resources(_reason, %__MODULE__{
         transport_kind: :mock,
         mock_mod: mod,
         mock_state: ms
       }) do
    if function_exported?(mod, :terminate, 1) do
      mod.terminate(ms)
    end

    :ok
  end

  defp cleanup_resources(_reason, _state), do: :ok

  defp hard_shutdown_reason?(:port_timeout), do: true
  defp hard_shutdown_reason?(:malformed_response), do: true
  defp hard_shutdown_reason?({:req_id_mismatch, _}), do: true
  defp hard_shutdown_reason?({:port_exited, _}), do: true
  defp hard_shutdown_reason?(_), do: false

  defp graceful_terminate_port(port, os_pid) do
    try do
      if Port.info(port) != nil do
        Port.command(port, Protocol.encode_shutdown(0))

        case wait_for_port_exit(port, @shutdown_timeout) do
          :exited ->
            :ok

          :timeout ->
            escalate_signals(port, os_pid)
        end

        if Port.info(port) != nil do
          Port.close(port)
        end
      end
    catch
      :error, _ -> :ok
    end
  end

  defp hard_terminate_port(port, os_pid) do
    try do
      if Port.info(port) != nil do
        escalate_signals(port, os_pid)

        if Port.info(port) != nil do
          Port.close(port)
        end
      end
    catch
      :error, _ -> :ok
    end
  end

  defp escalate_signals(port, os_pid) do
    signal_os_pid(os_pid, "TERM")

    case wait_for_port_exit(port, @sigterm_wait_ms) do
      :exited ->
        :ok

      :timeout ->
        signal_os_pid(os_pid, "KILL")
        _ = wait_for_port_exit(port, @sigkill_wait_ms)
        :ok
    end
  end

  defp wait_for_port_exit(port, timeout_ms) do
    deadline = System.monotonic_time(:millisecond) + timeout_ms
    do_wait_for_port_exit(port, deadline)
  end

  defp do_wait_for_port_exit(port, deadline) do
    remaining = max(deadline - System.monotonic_time(:millisecond), 0)

    receive do
      {^port, {:exit_status, _}} ->
        :exited

      {:EXIT, ^port, _} ->
        :exited

      {^port, {:data, _}} ->
        do_wait_for_port_exit(port, deadline)
    after
      remaining ->
        :timeout
    end
  end

  defp signal_os_pid(os_pid, sig) when is_integer(os_pid) and os_pid > 0 do
    case System.find_executable("kill") do
      nil ->
        :ok

      kill_bin ->
        try do
          System.cmd(kill_bin, ["-#{sig}", Integer.to_string(os_pid)], stderr_to_stdout: true)
        rescue
          _ -> :ok
        end

        :ok
    end
  end

  defp signal_os_pid(_, _), do: :ok

  defp safe_close_socket(nil), do: :ok

  defp safe_close_socket(sock) do
    try do
      :socket.close(sock)
    catch
      _, _ -> :ok
    end

    :ok
  end

  defp safe_remove_sock_files(sock_path, sock_dir) do
    if is_binary(sock_path), do: File.rm(sock_path)
    if is_binary(sock_dir), do: File.rmdir(sock_dir)
    :ok
  end

  # Timing & sequence helpers

  defp next_req_id(%__MODULE__{next_req_id: req_id} = state) do
    next_id = if req_id == 0xFFFFFFFF, do: 1, else: req_id + 1
    {req_id, %{state | next_req_id: next_id}}
  end

  defp validate_request_timeout(:infinity), do: {:ok, :infinity}

  defp validate_request_timeout(ms) when is_integer(ms) and ms >= 0, do: {:ok, ms}

  defp validate_request_timeout(other), do: {:error, {:invalid_request_timeout, other}}

  defp call_timeout(:infinity), do: :infinity
  defp call_timeout(:default), do: :infinity
  defp call_timeout(ms) when is_integer(ms) and ms >= 0, do: ms + 5_000

  defp compute_deadline_ms(ms) when is_integer(ms) and ms >= 0 do
    System.monotonic_time(:millisecond) + ms
  end

  defp compute_deadline_ms(_), do: nil

  defp compute_effective_timeout(:default, _deadline_ms, request_timeout) do
    case request_timeout do
      0 -> :expired
      tmo -> {:ok, tmo}
    end
  end

  defp compute_effective_timeout(:infinity, _deadline_ms, _request_timeout) do
    {:ok, :infinity}
  end

  defp compute_effective_timeout(0, _deadline_ms, _request_timeout), do: :expired

  defp compute_effective_timeout(_ms, deadline_ms, _request_timeout)
       when is_integer(deadline_ms) do
    remaining = deadline_ms - System.monotonic_time(:millisecond)
    if remaining <= 0, do: :expired, else: {:ok, remaining}
  end
end
