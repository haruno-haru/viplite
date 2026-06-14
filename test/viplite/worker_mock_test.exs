defmodule Viplite.WorkerMockTest do
  use ExUnit.Case, async: true

  import ExUnit.CaptureLog

  alias Viplite.{DriverInfo, InferenceResult, Network, Protocol}

  defmodule FakeTransport do
    def init(opts) do
      {:ok,
       %{
         loaded: Keyword.get(opts, :loaded, true),
         crash_on_op: Keyword.get(opts, :crash_on_op, nil),
         timeout_on_op: Keyword.get(opts, :timeout_on_op, nil),
         wrong_req_id: Keyword.get(opts, :wrong_req_id, false),
         networks: %{},
         next_id: 1
       }}
    end

    def handle_frame(frame, state) do
      {:ok, req_id, req} = Protocol.decode_request(frame)
      op = elem(req, 0)

      cond do
        state.crash_on_op == op ->
          {:crash, 139, state}

        state.timeout_on_op == op ->
          {:timeout, state}

        state.wrong_req_id ->
          {:reply, <<0::8, req_id + 99::32, 1::8, 1::32>>, state}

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
      {:reply, <<1::8, req_id::32, 0::signed-32, 0::16>>, state}
    end

    defp handle_req(req_id, {:load_network_memory, nbg, _tmo, _dev}, state) do
      id = state.next_id
      networks = Map.put(state.networks, id, byte_size(nbg))
      {:reply, encode_mock_net(req_id, id), %{state | networks: networks, next_id: id + 1}}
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
        {:reply, <<6::8, req_id::32, 0::signed-32, 0::16>>, state}
      end
    end

    defp handle_req(req_id, {:unload_network, id}, state) do
      if Map.has_key?(state.networks, id) do
        {:reply, <<0::8, req_id::32>>, %{state | networks: Map.delete(state.networks, id)}}
      else
        {:reply, <<6::8, req_id::32, 0::signed-32, 0::16>>, state}
      end
    end

    defp handle_req(req_id, {:infer, id, [input]}, state) do
      if Map.has_key?(state.networks, id) do
        out = for <<b <- input>>, into: <<>>, do: <<Bitwise.bxor(b, 0xFF)>>

        {:reply, <<0::8, req_id::32, 42::32, 1000::32, 1::32, byte_size(out)::32, out::binary>>,
         state}
      else
        {:reply, <<6::8, req_id::32, 0::signed-32, 0::16>>, state}
      end
    end

    defp handle_req(req_id, {:infer_dmabuf, id, _in_fds, _out_fds}, state) do
      if Map.has_key?(state.networks, id) do
        {:reply, <<0::8, req_id::32, 19::32, 500::32>>, state}
      else
        {:reply, <<6::8, req_id::32, 0::signed-32, 0::16>>, state}
      end
    end

    defp encode_mock_net(req_id, id) do
      <<0::8, req_id::32, id::32, 4::16, "mock", 0::32, 1::32, 1::32, 2::16, "in", 2::8, 4::32,
        1::32, 2::32, 0::32, 0::signed-32, 0.0::float-big-32, 0::signed-32, 4::32, 1::32, 3::16,
        "out", 2::8, 4::32, 1::32, 2::32, 0::32, 0::signed-32, 0.0::float-big-32, 0::signed-32,
        4::32>>
    end
  end

  test "full pure-Elixir GenServer lifecycle over mock transport" do
    {:ok, npu} = Viplite.start_link(transport: {FakeTransport, [loaded: true]})

    assert {:ok, %{loaded: true, protocol_version: 1}} = Viplite.ping(npu)

    assert {:ok, %DriverInfo{loaded: true, cid: 0x1000003B, device_count: 1}} =
             Viplite.driver_info(npu)

    assert {:ok, %Network{id: 1, name: "mock"} = net} = Viplite.load_network(npu, <<1, 2, 3, 4>>)
    assert {:ok, ^net} = Viplite.network_info(npu, net)

    assert {:ok, [<<0xFE, 0xFD, 0xFC, 0xFB>>]} = Viplite.infer(npu, net, [<<1, 2, 3, 4>>])

    assert {:ok,
            %InferenceResult{outputs: [<<0xAA, 0x55>>], inference_time_us: 42, total_cycles: 1000}} =
             Viplite.infer_with_stats(npu, net.id, [<<0x55, 0xAA>>])

    assert {:ok, %{inference_time_us: 19, total_cycles: 500}} =
             Viplite.infer_dmabuf(npu, net, [{3, 4}], [{4, 4}])

    assert :ok = Viplite.unload_network(npu, net)
    assert {:error, :network_not_found} = Viplite.infer(npu, net, [<<1, 2, 3, 4>>])
    assert :ok = Viplite.stop(npu)
  end

  test "validates invalid client arguments before touching transport" do
    {:ok, npu} = Viplite.start_link(transport: {FakeTransport, []})

    assert {:error, :invalid_network_id} = Viplite.infer(npu, 0, [<<1>>])
    assert {:error, :invalid_inputs} = Viplite.infer(npu, 1, [:not_a_binary])
    assert {:error, :invalid_dmabuf_descriptors} = Viplite.infer_dmabuf(npu, 1, [{-1, 4}], [])
    assert {:error, :invalid_path} = Viplite.load_network_file(npu, "")
    assert :ok = Viplite.stop(npu)
  end

  test "isolates vendor port crashes and recovers cleanly under OTP Supervisor" do
    name = :"viplite_sup_test_#{System.unique_integer([:positive])}"
    counter = :counters.new(1, [])

    defmodule CrashOnceTransport do
      def init(%{counter: counter}) do
        attempt = :counters.get(counter, 1)
        :counters.add(counter, 1, 1)
        FakeTransport.init(crash_on_op: if(attempt == 0, do: :infer, else: nil))
      end

      defdelegate handle_frame(frame, state), to: FakeTransport
    end

    {:ok, sup} =
      Supervisor.start_link(
        [{Viplite, name: name, transport: {CrashOnceTransport, %{counter: counter}}}],
        strategy: :one_for_one
      )

    {:ok, net} = Viplite.load_network(name, <<1, 2, 3, 4>>)
    pid_before = Process.whereis(name)

    capture_log(fn ->
      assert {:error, {:port_exited, 139}} = Viplite.infer(name, net, [<<1, 2, 3, 4>>])
    end)

    # Wait briefly for Supervisor to restart worker under the same registered name
    wait_for_restart(name, pid_before, 20)
    assert Process.whereis(name) != pid_before

    {:ok, net2} = Viplite.load_network(name, <<1, 2, 3, 4>>)
    assert {:ok, [<<0xFE, 0xFD, 0xFC, 0xFB>>]} = Viplite.infer(name, net2, [<<1, 2, 3, 4>>])

    Supervisor.stop(sup)
  end

  test "stops worker cleanly on timeout and detects req_id mismatch" do
    Process.flag(:trap_exit, true)

    capture_log(fn ->
      {:ok, tmo_pid} = Viplite.start_link(transport: {FakeTransport, [timeout_on_op: :ping]})
      assert {:error, :timeout} = Viplite.ping(tmo_pid)
      assert_receive {:EXIT, ^tmo_pid, :port_timeout}, 1_000
    end)

    {:ok, bad_pid} = Viplite.start_link(transport: {FakeTransport, [wrong_req_id: true]})
    assert {:error, {:req_id_mismatch, expected: 1, actual: 100}} = Viplite.ping(bad_pid)
    assert :ok = Viplite.stop(bad_pid)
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
