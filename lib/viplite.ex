defmodule Viplite do
  @moduledoc """
  Process-isolated VeriSilicon VIPLite NPU runtime for Elixir on Linux.

  `Viplite` runs all calls into proprietary VeriSilicon vendor libraries (`libNBGlinker.so` on
  VIPLite 2.x or `libVIPlite.so` on VIPLite 1.x) inside a dedicated OS worker process
  (`priv/viplite_port`) loaded dynamically via `dlopen(3)`. Vendor crashes cannot take down
  the BEAM VM, and the port executable compiles cleanly on any host or cross-toolchain with
  zero link-time dependency on proprietary vendor libraries.

  ## Example

      {:ok, npu} = Viplite.start_link()
      {:ok, info} = Viplite.driver_info(npu)

      if info.loaded do
        {:ok, net} = Viplite.load_network_file(npu, "/path/to/model.nb")
        {:ok, [output_bin]} = Viplite.infer(npu, net, input_bin)
        :ok = Viplite.unload_network(npu, net)
      end

  ## Supervision with Declarative Models

  `Viplite` implements `child_spec/1` and supports declarative `:models` so models load
  automatically on startup and reload automatically if the worker restarts:

      children = [
        {Viplite,
         name: MyApp.NPU,
         models: [
           yolo: "/opt/models/yolov8n.nb",
           cls: {"/opt/models/mobilenet.nb", hw_timeout: 5_000}
         ]}
      ]

      Supervisor.start_link(children, strategy: :one_for_one)
      {:ok, [out]} = Viplite.infer(MyApp.NPU, :yolo, input_bin)
  """

  alias Viplite.{DriverInfo, Error, InferenceResult, Network, Protocol, Worker}

  @type server :: GenServer.server()
  @type network_ref :: Network.t() | pos_integer() | atom()

  @type dmabuf_descriptor ::
          {:dmabuf, non_neg_integer() | map(), pos_integer()}
          | {:dmabuf, map()}
          | {non_neg_integer(), pos_integer()}
          | %{required(:fd) => non_neg_integer(), required(:size) => pos_integer()}
          | %{required(:fd) => non_neg_integer(), required(:byte_size) => pos_integer()}
          | %{required(String.t()) => integer()}

  @type infer_inputs :: binary() | [binary()] | %{optional(String.t()) => binary()}
  @type dmabuf_input :: binary() | dmabuf_descriptor()
  @type dmabuf_output :: :binary | dmabuf_descriptor()
  @type dmabuf_inputs ::
          dmabuf_input() | [dmabuf_input()] | %{optional(String.t()) => dmabuf_input()}
  @type dmabuf_outputs ::
          dmabuf_output() | [dmabuf_output()] | %{optional(String.t()) => dmabuf_output()}

  @type call_opt :: {:timeout, Worker.call_timeout()} | {:call_timeout, Worker.call_timeout()}
  @type load_opt ::
          call_opt()
          | {:hw_timeout, non_neg_integer()}
          | {:timeout_ms, non_neg_integer()}
          | {:device_index, non_neg_integer() | nil}

  @max_u32 0xFFFFFFFF
  @max_device_index 0xFFFFFFFE
  @max_fd 0x7FFFFFFF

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
  Probes whether a VIPLite shared library and NPU runtime can be initialized on this host.

  Spawns an unlinked temporary worker so driver initialization failures cannot affect the
  calling process.
  """
  @spec available?([Worker.option()]) :: boolean()
  def available?(opts \\ []) when is_list(opts) do
    probe_opts = Keyword.drop(opts, [:name, :models])

    case Worker.start(probe_opts) do
      {:ok, pid} ->
        try do
          case driver_info(pid, timeout: 5_000) do
            {:ok, %DriverInfo{loaded: true}} -> true
            _ -> false
          end
        after
          try do
            stop(pid, 2_000)
          catch
            :exit, _ -> :ok
          end
        end

      _ ->
        false
    end
  end

  @doc """
  Checks liveness of the isolated port worker without forcing library initialization.

  ## Options

    * `:timeout` - RPC timeout in milliseconds, `:infinity`, or `:default` (uses worker `:request_timeout`).
  """
  @spec ping(server(), [call_opt()] | Worker.call_timeout()) ::
          {:ok, %{loaded: boolean(), protocol_version: pos_integer()}} | {:error, Error.t()}
  def ping(server, opts \\ []) do
    with {:ok, timeout} <- parse_call_timeout_opt(opts) do
      Worker.call_op(server, :ping, :none, :empty, timeout)
    end
  end

  @doc """
  Queries driver load status, ABI version, hardware CID, device/core counts, and DMA-BUF support.

  Returns `{:ok, %Viplite.DriverInfo{loaded: false, ...}}` cleanly when no vendor library is
  installed on the host.
  """
  @spec driver_info(server(), [call_opt()] | Worker.call_timeout()) ::
          {:ok, DriverInfo.t()} | {:error, Error.t()}
  def driver_info(server, opts \\ []) do
    with {:ok, timeout} <- parse_call_timeout_opt(opts) do
      Worker.driver_info(server, timeout)
    end
  end

  @doc """
  Returns the map of declarative named models currently loaded in the worker.
  """
  @spec models(server(), [call_opt()] | Worker.call_timeout()) ::
          {:ok, %{optional(atom()) => Network.t()}} | {:error, Error.t()}
  def models(server, opts \\ []) do
    with {:ok, timeout} <- parse_call_timeout_opt(opts) do
      Worker.call_models(server, timeout)
    end
  end

  @doc """
  Loads and prepares a compiled NBG (`.nb`) network directly from raw binary bytes.

  ## Options

    * `:hw_timeout` (alias `:timeout_ms`) - Hardware execution timeout in milliseconds (`0..0xFFFFFFFF`, default `0`).
    * `:device_index` - Target NPU device index (`0..0xFFFFFFFE` or `nil` for driver default).
    * `:timeout` (alias `:call_timeout`) - RPC timeout in milliseconds, `:infinity`, or `:default`.
  """
  @spec load_network(server(), binary(), [load_opt()]) ::
          {:ok, Network.t()} | {:error, Error.t()}
  def load_network(server, nbg_binary, opts \\ []) do
    with :ok <- validate_nbg_binary(nbg_binary),
         {:ok, hw_timeout, device_index, timeout} <- parse_load_opts(opts) do
      Worker.load_network(server, nbg_binary, hw_timeout, device_index, timeout)
    end
  end

  @doc """
  Loads and prepares a compiled NBG (`.nb`) network from a filesystem path.

  Accepts the same options as `load_network/3`.
  """
  @spec load_network_file(server(), String.t(), [load_opt()]) ::
          {:ok, Network.t()} | {:error, Error.t()}
  def load_network_file(server, path, opts \\ []) do
    with :ok <- validate_file_path(path),
         {:ok, hw_timeout, device_index, timeout} <- parse_load_opts(opts) do
      Worker.load_network_file(server, path, hw_timeout, device_index, timeout)
    end
  end

  @doc """
  Queries metadata for a currently loaded network by `%Viplite.Network{}`, numeric ID,
  or declared model atom.
  """
  @spec network_info(server(), network_ref(), [call_opt()] | Worker.call_timeout()) ::
          {:ok, Network.t()} | {:error, Error.t()}
  def network_info(server, network_ref, opts \\ []) do
    with {:ok, target, _net} <- resolve_target_ref(network_ref),
         {:ok, timeout} <- parse_call_timeout_opt(opts) do
      Worker.call_op(server, :network_info, target, :empty, timeout)
    end
  end

  @doc """
  Unloads a prepared network and frees its NPU input/output buffers.
  """
  @spec unload_network(server(), network_ref(), [call_opt()] | Worker.call_timeout()) ::
          :ok | {:error, Error.t()}
  def unload_network(server, network_ref, opts \\ []) do
    with {:ok, target, _net} <- resolve_target_ref(network_ref),
         {:ok, timeout} <- parse_call_timeout_opt(opts),
         {:ok, :ok} <- Worker.call_op(server, :unload_network, target, :empty, timeout) do
      :ok
    end
  end

  @doc """
  Runs synchronous inference on a loaded network and returns `{:ok, output_binaries}`.

  `inputs` may be:
    * A single binary (convenience for single-input models),
    * A list of binaries matching `network.inputs` order, or
    * A map `%{input_name => binary}` when `network_ref` is a `%Viplite.Network{}` or declared model atom.
  """
  @spec infer(server(), network_ref(), infer_inputs(), [call_opt()] | Worker.call_timeout()) ::
          {:ok, [binary()]} | {:error, Error.t()}
  def infer(server, network_ref, inputs, opts \\ []) do
    case infer_with_stats(server, network_ref, inputs, opts) do
      {:ok, %InferenceResult{outputs: outputs}} -> {:ok, outputs}
      {:error, %Error{} = err} -> {:error, err}
    end
  end

  @doc """
  Runs synchronous inference and returns `%Viplite.InferenceResult{}` with outputs and
  hardware profiling counters (`inference_time_us` and `total_cycles`).
  """
  @spec infer_with_stats(
          server(),
          network_ref(),
          infer_inputs(),
          [call_opt()] | Worker.call_timeout()
        ) :: {:ok, InferenceResult.t()} | {:error, Error.t()}
  def infer_with_stats(server, network_ref, inputs, opts \\ []) do
    with {:ok, target, net} <- resolve_target_ref(network_ref),
         {:ok, timeout} <- parse_call_timeout_opt(opts),
         {:ok, inputs_spec} <- validate_and_prepare_infer_inputs(target, net, inputs) do
      Worker.infer_with_stats(server, target, inputs_spec, timeout)
    end
  end

  @doc """
  Runs zero-copy or mixed binary/DMA-BUF inference on Linux over `AF_UNIX` `SCM_RIGHTS`
  file descriptor passing.

  Each input element may be:
    * A `binary()` tensor payload,
    * `{:dmabuf, fd, byte_size}` or `{:dmabuf, %{fd: fd}, byte_size}`,
    * A struct or map with `%{fd: fd, size: byte_size}` (or `byte_size` / string keys), or
    * A `{fd, byte_size}` tuple.

  Each output element may be:
    * `:binary` (returns the output bytes in `result.outputs`), or
    * Any DMA-BUF descriptor accepted for inputs (returns `:dmabuf` at that index in `result.outputs`).

  Single-tensor models may pass a single input/output item directly instead of a 1-element list.
  Named maps `%{tensor_name => descriptor}` are also supported for `%Viplite.Network{}` and
  declared model atoms.
  """
  @spec infer_dmabuf(
          server(),
          network_ref(),
          dmabuf_inputs(),
          dmabuf_outputs(),
          [call_opt()] | Worker.call_timeout()
        ) :: {:ok, InferenceResult.t()} | {:error, Error.t()}
  def infer_dmabuf(server, network_ref, inputs, outputs, opts \\ []) do
    with {:ok, target, net} <- resolve_target_ref(network_ref),
         {:ok, timeout} <- parse_call_timeout_opt(opts),
         {:ok, in_spec, out_spec} <- validate_and_prepare_dmabuf(target, net, inputs, outputs) do
      Worker.infer_dmabuf(server, target, in_spec, out_spec, timeout)
    end
  end

  # Caller-side validation helpers

  defp resolve_target_ref(%Network{id: id, worker_ref: ref} = net)
       when is_integer(id) and id >= 1 and id <= @max_u32 do
    {:ok, {:id, id, ref}, net}
  end

  defp resolve_target_ref(id) when is_integer(id) and id >= 1 and id <= @max_u32 do
    {:ok, {:id, id, nil}, nil}
  end

  defp resolve_target_ref(name) when is_atom(name) and name not in [nil, true, false] do
    {:ok, {:model, name}, nil}
  end

  defp resolve_target_ref(_) do
    {:error, Error.new(:invalid_network_id)}
  end

  defp parse_call_timeout_opt(opts) when is_list(opts) do
    if Keyword.keyword?(opts) do
      tmo = Keyword.get(opts, :timeout, Keyword.get(opts, :call_timeout, :default))
      validate_timeout_value(tmo)
    else
      {:error, Error.new(:invalid_options, nil, "Options must be a keyword list")}
    end
  end

  defp parse_call_timeout_opt(timeout), do: validate_timeout_value(timeout)

  defp validate_timeout_value(:default), do: {:ok, :default}
  defp validate_timeout_value(:infinity), do: {:ok, :infinity}
  defp validate_timeout_value(ms) when is_integer(ms) and ms >= 0, do: {:ok, ms}

  defp validate_timeout_value(other) do
    {:error, Error.new(:invalid_options, nil, "Invalid :timeout option: #{inspect(other)}")}
  end

  defp parse_load_opts(opts) when is_list(opts) do
    if Keyword.keyword?(opts) do
      hw_tmo = Keyword.get(opts, :hw_timeout, Keyword.get(opts, :timeout_ms, 0))
      dev_idx = Keyword.get(opts, :device_index, nil)
      call_tmo = Keyword.get(opts, :timeout, Keyword.get(opts, :call_timeout, :default))

      with :ok <- validate_hw_timeout(hw_tmo),
           :ok <- validate_device_index(dev_idx),
           {:ok, timeout} <- validate_timeout_value(call_tmo) do
        {:ok, hw_tmo, dev_idx, timeout}
      end
    else
      {:error, Error.new(:invalid_options, nil, "Options must be a keyword list")}
    end
  end

  defp parse_load_opts(_) do
    {:error, Error.new(:invalid_options, nil, "Options must be a keyword list")}
  end

  defp validate_hw_timeout(ms) when is_integer(ms) and ms >= 0 and ms <= @max_u32, do: :ok

  defp validate_hw_timeout(other) do
    {:error,
     Error.new(
       :invalid_options,
       nil,
       "Invalid :hw_timeout/:timeout_ms option (must be 0..0xFFFFFFFF): #{inspect(other)}"
     )}
  end

  defp validate_device_index(nil), do: :ok

  defp validate_device_index(idx)
       when is_integer(idx) and idx >= 0 and idx <= @max_device_index,
       do: :ok

  defp validate_device_index(other) do
    {:error,
     Error.new(
       :invalid_options,
       nil,
       "Invalid :device_index option (must be nil or 0..0xFFFFFFFE): #{inspect(other)}"
     )}
  end

  defp validate_nbg_binary(nbg) when is_binary(nbg) do
    cond do
      byte_size(nbg) == 0 ->
        {:error, Error.new(:invalid_request, nil, "Empty NBG binary")}

      17 + byte_size(nbg) > Protocol.max_frame_bytes() ->
        {:error, Error.new(:frame_too_large)}

      true ->
        :ok
    end
  end

  defp validate_nbg_binary(_) do
    {:error, Error.new(:invalid_request, nil, "NBG payload must be a binary")}
  end

  defp validate_file_path(path) when is_binary(path) do
    len = byte_size(path)

    if len == 0 or len > 65_535 or :binary.match(path, <<0>>) != :nomatch do
      {:error, Error.new(:invalid_path)}
    else
      :ok
    end
  end

  defp validate_file_path(_), do: {:error, Error.new(:invalid_path)}

  defp validate_and_prepare_infer_inputs(_target, net, bin) when is_binary(bin) do
    validate_infer_binary_list(net, [bin])
  end

  defp validate_and_prepare_infer_inputs(_target, net, bins) when is_list(bins) do
    if Enum.all?(bins, &is_binary/1) do
      validate_infer_binary_list(net, bins)
    else
      {:error, Error.new(:invalid_inputs, nil, "All inference inputs must be binaries")}
    end
  end

  defp validate_and_prepare_infer_inputs(target, %Network{inputs: specs} = net, input_map)
       when is_map(input_map) and not is_struct(input_map) do
    with :ok <- validate_named_binary_map(input_map),
         {:ok, ordered} <- order_map_by_specs(input_map, specs, :invalid_inputs) do
      _ = target
      validate_infer_binary_list(net, ordered)
    end
  end

  defp validate_and_prepare_infer_inputs({:model, _name}, nil, input_map)
       when is_map(input_map) and not is_struct(input_map) do
    with :ok <- validate_named_binary_map(input_map),
         :ok <- validate_infer_frame_size(Map.values(input_map)) do
      {:ok, {:named_binaries, input_map}}
    end
  end

  defp validate_and_prepare_infer_inputs(_target, nil, input_map)
       when is_map(input_map) and not is_struct(input_map) do
    {:error,
     Error.new(
       :invalid_inputs,
       nil,
       "Named input maps require a %Viplite.Network{} struct or declared model atom"
     )}
  end

  defp validate_and_prepare_infer_inputs(_target, _net, _other) do
    {:error, Error.new(:invalid_inputs)}
  end

  defp validate_named_binary_map(map) do
    valid? =
      Enum.all?(map, fn {k, v} ->
        is_binary(k) and is_binary(v)
      end)

    if valid?,
      do: :ok,
      else: {:error, Error.new(:invalid_inputs, nil, "Named inputs must map strings to binaries")}
  end

  defp validate_infer_binary_list(nil, bins) do
    with :ok <- validate_infer_frame_size(bins) do
      {:ok, {:binaries, bins}}
    end
  end

  defp validate_infer_binary_list(%Network{inputs: specs}, bins) do
    cond do
      length(bins) != length(specs) ->
        {:error,
         Error.new(
           :invalid_input_count,
           nil,
           "Expected #{length(specs)} inputs, got #{length(bins)}"
         )}

      true ->
        with :ok <- validate_binary_sizes_against_specs(bins, specs),
             :ok <- validate_infer_frame_size(bins) do
          {:ok, {:binaries, bins}}
        end
    end
  end

  defp validate_binary_sizes_against_specs(bins, specs) do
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

  defp validate_infer_frame_size(bins) do
    total = Enum.reduce(bins, 13, fn bin, acc -> acc + 4 + byte_size(bin) end)

    if total > Protocol.max_frame_bytes() do
      {:error, Error.new(:frame_too_large)}
    else
      :ok
    end
  end

  defp validate_and_prepare_dmabuf(target, net, inputs, outputs) do
    with {:ok, in_spec} <- normalize_dmabuf_collection(inputs, :input, target, net),
         {:ok, out_spec} <- normalize_dmabuf_collection(outputs, :output, target, net),
         :ok <- validate_dmabuf_limits(in_spec, out_spec, net) do
      {:ok, in_spec, out_spec}
    end
  end

  defp normalize_dmabuf_collection(items, role, _target, net) when is_list(items) do
    with {:ok, normalized} <- normalize_dmabuf_items(items, role) do
      _ = net
      {:ok, {:list, normalized}}
    end
  end

  defp normalize_dmabuf_collection(map, role, target, net)
       when is_map(map) and not is_struct(map) do
    # Distinguish a single DMA-BUF map (%{fd: ..., size: ...}) from a named tensor map.
    case normalize_dmabuf_descriptor(map) do
      {:ok, desc} ->
        {:ok, {:list, [desc]}}

      :error ->
        normalize_named_dmabuf_map(map, role, target, net)
    end
  end

  defp normalize_dmabuf_collection(single_item, role, _target, _net) do
    case normalize_dmabuf_item(single_item, role) do
      {:ok, norm} -> {:ok, {:list, [norm]}}
      {:error, %Error{} = err} -> {:error, err}
    end
  end

  defp normalize_named_dmabuf_map(map, role, {:model, _name}, nil) do
    Enum.reduce_while(map, {:ok, %{}}, fn
      {k, v}, {:ok, acc} when is_binary(k) ->
        case normalize_dmabuf_item(v, role) do
          {:ok, norm} -> {:cont, {:ok, Map.put(acc, k, norm)}}
          {:error, %Error{} = err} -> {:halt, {:error, err}}
        end

      _, _ ->
        {:halt, {:error, Error.new(:invalid_dmabuf_descriptors)}}
    end)
    |> case do
      {:ok, normalized_map} -> {:ok, {:map, normalized_map}}
      error -> error
    end
  end

  defp normalize_named_dmabuf_map(map, role, _target, %Network{} = net) do
    specs = if role == :input, do: net.inputs, else: net.outputs
    err_reason = if role == :input, do: :invalid_inputs, else: :invalid_outputs

    with {:ok, ordered} <- order_map_by_specs(map, specs, err_reason),
         {:ok, normalized} <- normalize_dmabuf_items(ordered, role) do
      {:ok, {:list, normalized}}
    end
  end

  defp normalize_named_dmabuf_map(_map, _role, _target, nil) do
    {:error,
     Error.new(
       :invalid_dmabuf_descriptors,
       nil,
       "Named tensor maps require a %Viplite.Network{} struct or declared model atom"
     )}
  end

  defp normalize_dmabuf_items(items, role) do
    Enum.reduce_while(items, {:ok, []}, fn item, {:ok, acc} ->
      case normalize_dmabuf_item(item, role) do
        {:ok, norm} -> {:cont, {:ok, [norm | acc]}}
        {:error, %Error{} = err} -> {:halt, {:error, err}}
      end
    end)
    |> case do
      {:ok, rev} -> {:ok, Enum.reverse(rev)}
      error -> error
    end
  end

  defp normalize_dmabuf_item(bin, :input) when is_binary(bin), do: {:ok, {:binary, bin}}
  defp normalize_dmabuf_item(:binary, :output), do: {:ok, :binary}

  defp normalize_dmabuf_item(desc, _role) do
    case normalize_dmabuf_descriptor(desc) do
      {:ok, normalized} -> {:ok, normalized}
      :error -> {:error, Error.new(:invalid_dmabuf_descriptors)}
    end
  end

  defp normalize_dmabuf_descriptor({:dmabuf, fd, size})
       when is_integer(fd) and fd >= 0 and fd <= @max_fd and
              is_integer(size) and size >= 1 and size <= @max_u32 do
    {:ok, {:dmabuf, fd, size}}
  end

  defp normalize_dmabuf_descriptor({:dmabuf, map, size})
       when is_map(map) and is_integer(size) and size >= 1 and size <= @max_u32 do
    with {:ok, fd} <- extract_fd(map) do
      {:ok, {:dmabuf, fd, size}}
    end
  end

  defp normalize_dmabuf_descriptor({:dmabuf, map}) when is_map(map) do
    normalize_dmabuf_descriptor(map)
  end

  defp normalize_dmabuf_descriptor({fd, size})
       when is_integer(fd) and fd >= 0 and fd <= @max_fd and
              is_integer(size) and size >= 1 and size <= @max_u32 do
    {:ok, {:dmabuf, fd, size}}
  end

  defp normalize_dmabuf_descriptor(map) when is_map(map) do
    with {:ok, fd} <- extract_fd(map),
         {:ok, size} <- extract_size(map) do
      {:ok, {:dmabuf, fd, size}}
    end
  end

  defp normalize_dmabuf_descriptor(_), do: :error

  defp extract_fd(%{fd: fd}) when is_integer(fd) and fd >= 0 and fd <= @max_fd, do: {:ok, fd}

  defp extract_fd(%{"fd" => fd}) when is_integer(fd) and fd >= 0 and fd <= @max_fd,
    do: {:ok, fd}

  defp extract_fd(_), do: :error

  defp extract_size(%{size: sz}) when is_integer(sz) and sz >= 1 and sz <= @max_u32,
    do: {:ok, sz}

  defp extract_size(%{byte_size: sz}) when is_integer(sz) and sz >= 1 and sz <= @max_u32,
    do: {:ok, sz}

  defp extract_size(%{"size" => sz}) when is_integer(sz) and sz >= 1 and sz <= @max_u32,
    do: {:ok, sz}

  defp extract_size(%{"byte_size" => sz}) when is_integer(sz) and sz >= 1 and sz <= @max_u32,
    do: {:ok, sz}

  defp extract_size(_), do: :error

  defp validate_dmabuf_limits(in_spec, out_spec, net) do
    in_items = dmabuf_spec_values(in_spec)
    out_items = dmabuf_spec_values(out_spec)
    fd_count = length(Protocol.extract_dmabuf_fds(in_items, out_items))

    frame_bytes =
      Enum.reduce(in_items, 21, fn
        {:binary, bin}, acc -> acc + 5 + byte_size(bin)
        {:dmabuf, _fd, _sz}, acc -> acc + 5
      end) +
        Enum.reduce(out_items, 0, fn
          :binary, acc -> acc + 1
          {:dmabuf, _fd, _sz}, acc -> acc + 5
        end)

    cond do
      fd_count > Protocol.max_dmabuf_fds() ->
        {:error,
         Error.new(
           :invalid_dmabuf_descriptors,
           nil,
           "DMA-BUF fd count exceeds maximum (#{Protocol.max_dmabuf_fds()})"
         )}

      frame_bytes > Protocol.max_frame_bytes() ->
        {:error, Error.new(:frame_too_large)}

      match?(%Network{}, net) ->
        validate_dmabuf_against_net(in_items, out_items, net)

      true ->
        :ok
    end
  end

  defp dmabuf_spec_values({:list, list}), do: list
  defp dmabuf_spec_values({:map, map}), do: Map.values(map)

  defp validate_dmabuf_against_net(inputs, outputs, %Network{inputs: in_specs, outputs: out_specs}) do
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
        with :ok <- validate_dmabuf_inputs_against_specs(inputs, in_specs) do
          validate_dmabuf_outputs_against_specs(outputs, out_specs)
        end
    end
  end

  defp validate_dmabuf_inputs_against_specs(inputs, specs) do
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

  defp validate_dmabuf_outputs_against_specs(outputs, specs) do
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

  defp order_map_by_specs(map, specs, err_reason) do
    expected_names = MapSet.new(specs, & &1.name)
    provided_names = MapSet.new(Map.keys(map))

    if expected_names != provided_names do
      {:error,
       Error.new(
         err_reason,
         nil,
         "Tensor map keys #{inspect(Map.keys(map))} do not match network tensors #{inspect(Enum.map(specs, & &1.name))}"
       )}
    else
      {:ok, Enum.map(specs, fn spec -> Map.fetch!(map, spec.name) end)}
    end
  end
end
