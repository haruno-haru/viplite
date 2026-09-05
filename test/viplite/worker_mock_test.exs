defmodule Viplite.WorkerMockTest do
  use ExUnit.Case, async: true

  import ExUnit.CaptureLog

  alias Viplite.{DriverInfo, Error, InferenceResult, Network, Protocol}

  defmodule FakeTransport do
    def init(opts) do
      {:ok,
       %{
         loaded: Keyword.get(opts, :loaded, true),
         crash_on_op: Keyword.get(opts, :crash_on_op, nil),
         timeout_on_op: Keyword.get(opts, :timeout_on_op, nil),
         wrong_req_id: Keyword.get(opts, :wrong_req_id, false),
         malformed_reply: Keyword.get(opts, :malformed_reply, false),
         delay_ms: Keyword.get(opts, :delay_ms, 0),
         infer_counter: Keyword.get(opts, :infer_counter, nil),
         networks: %{},
         next_id: 1
       }}
    end

    def handle_frame(frame, state) do
      if state.delay_ms > 0 do
        Process.sleep(state.delay_ms)
      end

      {:ok, req_id, req} = Protocol.decode_request(frame)
      op = elem(req, 0)

      cond do
        state.crash_on_op == op ->
          {:crash, 139, state}

        state.timeout_on_op == op ->
          {:timeout, state}

        state.wrong_req_id ->
          {:reply, <<0::8, req_id + 99::32, 1::8, 1::32>>, state}

        state.malformed_reply ->
          {:reply, <<0::8, req_id::32, 0xFF>>, state}

        true ->
          handle_req(req_id, req, state)
      end
    end

    defp handle_req(req_id, {:ping}, state) do
      loaded_byte = if state.loaded, do: 1, else: 0
      {:reply, <<0::8, req_id::32, loaded_byte::8, 1::32>>, state}
    end

    defp handle_req(req_id, {:driver_info}, %{loaded: true} = state) do
      lib = "libNBGlinker.so"

      resp =
        <<0::8, req_id::32, 1::8, 0::8, 0::signed-32, byte_size(lib)::16, lib::binary, 0::16,
          0x00020003::32, 0x1000003B::32, 1::32, 1::32, 1::8>>

      {:reply, resp, state}
    end

    defp handle_req(req_id, {:driver_info}, %{loaded: false} = state) do
      err = "not found"

      resp =
        <<0::8, req_id::32, 0::8, 1::8, 0::signed-32, 0::16, byte_size(err)::16, err::binary,
          0::32, 0::32, 0::32, 0::8>>

      {:reply, resp, state}
    end

    defp handle_req(req_id, {:load_network_memory, _nbg, _tmo, _dev}, %{loaded: false} = state) do
      msg = "dlopen failed"
      {:reply, <<1::8, req_id::32, 0::signed-32, byte_size(msg)::16, msg::binary>>, state}
    end

    defp handle_req(req_id, {:load_network_memory, nbg, _tmo, _dev}, state) do
      id = state.next_id
      networks = Map.put(state.networks, id, byte_size(nbg))
      {:reply, encode_mock_net(req_id, id), %{state | networks: networks, next_id: id + 1}}
    end

    defp handle_req(req_id, {:load_network_file, "/missing.nb", _tmo, _dev}, state) do
      msg = "No such file or directory"
      {:reply, <<14::8, req_id::32, 0::signed-32, byte_size(msg)::16, msg::binary>>, state}
    end

    defp handle_req(req_id, {:load_network_file, _path, _tmo, _dev}, state) do
      id = state.next_id
      networks = Map.put(state.networks, id, 16)
      {:reply, encode_mock_net(req_id, id), %{state | networks: networks, next_id: id + 1}}
    end

    defp handle_req(req_id, {:network_info, id}, state) do
      if Map.has_key?(state.networks, id) do
        {:reply, encode_mock_net(req_id, id), state}
      else
        msg = "Network not found"
        {:reply, <<6::8, req_id::32, 0::signed-32, byte_size(msg)::16, msg::binary>>, state}
      end
    end

    defp handle_req(req_id, {:unload_network, id}, state) do
      if Map.has_key?(state.networks, id) do
        {:reply, <<0::8, req_id::32>>, %{state | networks: Map.delete(state.networks, id)}}
      else
        msg = "Network not found"
        {:reply, <<6::8, req_id::32, 0::signed-32, byte_size(msg)::16, msg::binary>>, state}
      end
    end

    defp handle_req(req_id, {:infer, id, [input]}, state) do
      if state.infer_counter do
        :counters.add(state.infer_counter, 1, 1)
      end

      if Map.has_key?(state.networks, id) do
        out = for <<b <- input>>, into: <<>>, do: <<Bitwise.bxor(b, 0xFF)>>

        {:reply, <<0::8, req_id::32, 42::32, 1000::32, 1::32, byte_size(out)::32, out::binary>>,
         state}
      else
        msg = "Network not found"
        {:reply, <<6::8, req_id::32, 0::signed-32, byte_size(msg)::16, msg::binary>>, state}
      end
    end

    defp handle_req(req_id, {:infer_dmabuf, id, _fd_count, _inputs, outputs}, state) do
      if Map.has_key?(state.networks, id) do
        out_frames =
          Enum.map(outputs, fn
            :binary -> <<0::8, 4::32, 0xAA, 0xBB, 0xCC, 0xDD>>
            {:dmabuf, _sz} -> <<1::8>>
          end)

        resp =
          IO.iodata_to_binary([
            <<0::8, req_id::32, 19::32, 500::32, length(outputs)::32>>,
            out_frames
          ])

        {:reply, resp, state}
      else
        msg = "Network not found"
        {:reply, <<6::8, req_id::32, 0::signed-32, byte_size(msg)::16, msg::binary>>, state}
      end
    end

    defp encode_mock_net(req_id, id) do
      <<0::8, req_id::32, id::32, 4::16, "mock", 0::32, 1::32, 1::32, 2::16, "in", 2::8, 4::32,
        1::32, 2::32, 0::32, 0::signed-32, 1.0::float-big-32, 0::signed-32, 4::32, 1::32, 3::16,
        "out", 2::8, 4::32, 1::32, 2::32, 0::32, 0::signed-32, 1.0::float-big-32, 0::signed-32,
        4::32>>
    end
  end

  test "full pure-Elixir GenServer lifecycle over mock transport" do
    {:ok, npu} = Viplite.start_link(transport: {FakeTransport, [loaded: true]})

    assert {:ok, %{loaded: true, protocol_version: 1}} = Viplite.ping(npu)

    assert {:ok, %DriverInfo{loaded: true, cid: 0x1000003B, device_count: 1}} =
             Viplite.driver_info(npu)

    assert {:ok, %Network{id: 1, name: "mock", worker_ref: ref} = net} =
             Viplite.load_network(npu, <<1, 2, 3, 4>>)

    assert is_reference(ref)
    assert {:ok, ^net} = Viplite.network_info(npu, net)

    # Single binary, list, and named map inputs all work
    assert {:ok, [<<0xFE, 0xFD, 0xFC, 0xFB>>]} = Viplite.infer(npu, net, <<1, 2, 3, 4>>)
    assert {:ok, [<<0xFE, 0xFD, 0xFC, 0xFB>>]} = Viplite.infer(npu, net, [<<1, 2, 3, 4>>])

    assert {:ok, [<<0xFE, 0xFD, 0xFC, 0xFB>>]} =
             Viplite.infer(npu, net, %{"in" => <<1, 2, 3, 4>>})

    assert {:ok,
            %InferenceResult{
              outputs: [<<0xAA, 0x55, 0xAA, 0x55>>],
              inference_time_us: 42,
              total_cycles: 1000
            }} =
             Viplite.infer_with_stats(npu, net.id, [<<0x55, 0xAA, 0x55, 0xAA>>])

    # Mixed and full DMA-BUF return %InferenceResult{} consistently
    assert {:ok, %InferenceResult{outputs: [:dmabuf], inference_time_us: 19, total_cycles: 500}} =
             Viplite.infer_dmabuf(npu, net, [%{fd: 3, size: 4}], [{:dmabuf, 4, 4}])

    assert {:ok,
            %InferenceResult{
              outputs: [<<0xAA, 0xBB, 0xCC, 0xDD>>],
              inference_time_us: 19,
              total_cycles: 500
            }} = Viplite.infer_dmabuf(npu, net, {:dmabuf, %{"fd" => 3}, 4}, :binary)

    assert :ok = Viplite.unload_network(npu, net)

    assert {:error, %Error{reason: :network_not_found, message: "Network not found"}} =
             Viplite.infer(npu, net, [<<1, 2, 3, 4>>])

    assert :ok = Viplite.stop(npu)
  end

  test "validates all caller arguments and options before touching worker so bad args never crash it" do
    {:ok, npu} = Viplite.start_link(transport: {FakeTransport, []})
    {:ok, net} = Viplite.load_network(npu, <<1, 2, 3, 4>>)

    assert {:error, %Error{reason: :invalid_network_id}} = Viplite.infer(npu, 0, [<<1>>])
    assert {:error, %Error{reason: :invalid_network_id}} = Viplite.infer(npu, -5, [<<1>>])
    assert {:error, %Error{reason: :invalid_inputs}} = Viplite.infer(npu, 1, [:not_a_binary])

    assert {:error, %Error{reason: :invalid_inputs}} =
             Viplite.infer(npu, 1, %{"in" => <<1, 2, 3, 4>>})

    assert {:error, %Error{reason: :invalid_input_count}} = Viplite.infer(npu, net, [])
    assert {:error, %Error{reason: :invalid_input_size}} = Viplite.infer(npu, net, <<1, 2>>)

    assert {:error, %Error{reason: :invalid_inputs}} =
             Viplite.infer(npu, net, %{"wrong" => <<1, 2, 3, 4>>})

    assert {:error, %Error{reason: :invalid_dmabuf_descriptors}} =
             Viplite.infer_dmabuf(npu, 1, [{-1, 4}], [])

    assert {:error, %Error{reason: :invalid_path}} = Viplite.load_network_file(npu, "")
    assert {:error, %Error{reason: :invalid_path}} = Viplite.load_network_file(npu, "a\0b")
    assert {:error, %Error{reason: :invalid_request}} = Viplite.load_network(npu, <<>>)
    assert {:error, %Error{reason: :invalid_request}} = Viplite.load_network(npu, :not_binary)

    assert {:error, %Error{reason: :invalid_options}} =
             Viplite.load_network(npu, <<1>>, hw_timeout: -1)

    assert {:error, %Error{reason: :invalid_options}} =
             Viplite.load_network(npu, <<1>>, timeout_ms: 0x1_0000_0000)

    assert {:error, %Error{reason: :invalid_options}} =
             Viplite.load_network(npu, <<1>>, device_index: 0xFFFFFFFF)

    assert {:error, %Error{reason: :invalid_options}} = Viplite.ping(npu, timeout: -5)
    assert {:error, %Error{reason: :invalid_options}} = Viplite.ping(npu, :not_a_timeout)

    # Worker is still completely alive and responsive after all invalid calls
    assert Process.alive?(npu)
    assert {:ok, %{loaded: true, protocol_version: 1}} = Viplite.ping(npu)
    assert :ok = Viplite.stop(npu)
  end

  test "supports timeout: 0, custom request_timeout, and skips expired queued deadlines" do
    counter = :counters.new(1, [])

    {:ok, npu} =
      Viplite.start_link(
        request_timeout: :infinity,
        transport: {FakeTransport, [delay_ms: 80, infer_counter: counter]}
      )

    {:ok, net} = Viplite.load_network(npu, <<1, 2, 3, 4>>)

    # timeout: 0 fails cleanly before dispatch without killing the worker
    assert {:error, %Error{reason: :timeout}} = Viplite.ping(npu, timeout: 0)
    assert Process.alive?(npu)

    # Queue a slow call and a second call whose deadline expires while waiting in mailbox
    slow_task = Task.async(fn -> Viplite.infer(npu, net, <<1, 2, 3, 4>>) end)
    Process.sleep(10)
    expired_task = Task.async(fn -> Viplite.infer(npu, net, <<1, 2, 3, 4>>, timeout: 20) end)

    assert {:ok, [<<0xFE, 0xFD, 0xFC, 0xFB>>]} = Task.await(slow_task, 2_000)
    assert {:error, %Error{reason: :timeout}} = Task.await(expired_task, 2_000)

    # The expired request was skipped and never invoked NPU inference!
    assert :counters.get(counter, 1) == 1
    assert Process.alive?(npu)
    assert :ok = Viplite.stop(npu)
  end

  test "detects stale network handles and reloads declarative models after supervisor restart" do
    name = :"viplite_sup_test_#{System.unique_integer([:positive])}"
    counter = :counters.new(1, [])

    defmodule CrashOnceTransport do
      def init(%{counter: counter}) do
        attempt = :counters.get(counter, 1)
        :counters.add(counter, 1, 1)
        FakeTransport.init(crash_on_op: if(attempt == 0, do: :network_info, else: nil))
      end

      defdelegate handle_frame(frame, state), to: FakeTransport
    end

    {:ok, sup} =
      Supervisor.start_link(
        [
          {Viplite,
           name: name,
           models: [cls: {:binary, <<1, 2, 3, 4>>, hw_timeout: 5_000}],
           transport: {CrashOnceTransport, %{counter: counter}}}
        ],
        strategy: :one_for_one
      )

    assert {:ok, %{cls: %Network{id: 1} = old_net}} = Viplite.models(name)

    assert {:ok, [<<0xFE, 0xFD, 0xFC, 0xFB>>]} =
             Viplite.infer(name, :cls, %{"in" => <<1, 2, 3, 4>>})

    pid_before = Process.whereis(name)

    capture_log(fn ->
      assert {:error, %Error{reason: {:port_exited, 139}}} = Viplite.network_info(name, :cls)
    end)

    wait_for_restart(name, pid_before, 50)
    assert Process.whereis(name) != pid_before

    # Stale handle from the previous worker instance is rejected even though new worker also has id: 1
    assert {:error, %Error{reason: :stale_network}} = Viplite.infer(name, old_net, <<1, 2, 3, 4>>)

    # Declarative :cls model was automatically reloaded by the restarted worker
    assert {:ok, %{cls: %Network{id: 1} = new_net}} = Viplite.models(name)
    assert new_net.worker_ref != old_net.worker_ref
    assert {:ok, [<<0xFE, 0xFD, 0xFC, 0xFB>>]} = Viplite.infer(name, :cls, <<1, 2, 3, 4>>)

    assert {:error, %Error{reason: :model_not_found}} =
             Viplite.infer(name, :missing, <<1, 2, 3, 4>>)

    Supervisor.stop(sup)
  end

  test "stops worker cleanly on timeout, req_id mismatch, and malformed response" do
    Process.flag(:trap_exit, true)

    capture_log(fn ->
      {:ok, tmo_pid} = Viplite.start_link(transport: {FakeTransport, [timeout_on_op: :ping]})
      assert {:error, %Error{reason: :timeout}} = Viplite.ping(tmo_pid)
      assert_receive {:EXIT, ^tmo_pid, :port_timeout}, 1_000
    end)

    capture_log(fn ->
      {:ok, bad_id_pid} = Viplite.start_link(transport: {FakeTransport, [wrong_req_id: true]})

      assert {:error, %Error{reason: {:req_id_mismatch, expected: 1, actual: 100}}} =
               Viplite.ping(bad_id_pid)

      assert_receive {:EXIT, ^bad_id_pid, {:req_id_mismatch, expected: 1, actual: 100}}, 1_000
    end)

    capture_log(fn ->
      {:ok, bad_frame_pid} =
        Viplite.start_link(transport: {FakeTransport, [malformed_reply: true]})

      assert {:error, %Error{reason: :malformed_response}} = Viplite.ping(bad_frame_pid)
      assert_receive {:EXIT, ^bad_frame_pid, :malformed_response}, 1_000
    end)
  end

  test "fails cleanly during init when a declarative model cannot be loaded" do
    Process.flag(:trap_exit, true)

    assert {:error, {:model_load_failed, :broken, %Error{reason: :file_io_error}}} =
             Viplite.start_link(
               models: [broken: "/missing.nb"],
               transport: {FakeTransport, []}
             )
  end

  defp wait_for_restart(_name, _old_pid, 0), do: flunk("worker did not restart")

  defp wait_for_restart(name, old_pid, tries) do
    case Process.whereis(name) do
      pid when is_pid(pid) and pid != old_pid ->
        :ok

      _ ->
        Process.sleep(10)
        wait_for_restart(name, old_pid, tries - 1)
    end
  end
end
