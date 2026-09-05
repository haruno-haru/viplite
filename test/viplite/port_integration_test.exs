defmodule Viplite.PortIntegrationTest do
  use ExUnit.Case, async: false

  import ExUnit.CaptureLog

  alias Viplite.{DriverInfo, Error, InferenceResult, Network, TensorSpec}

  describe "real viplite_port without vendor shared library" do
    test "reports unloaded driver, preserves dlerror message, and available?/1 returns false" do
      missing_lib = "/nonexistent/path/libVIPlite.so"
      assert Viplite.available?(library_path: missing_lib) == false

      {:ok, npu} = Viplite.start_link(library_path: missing_lib)

      assert {:ok, %{loaded: false, protocol_version: 1}} = Viplite.ping(npu)

      assert {:ok,
              %DriverInfo{
                loaded: false,
                library_path: nil,
                version: 0,
                version_tuple: nil,
                cid: 0,
                device_count: 0,
                core_counts: [],
                dmabuf_supported: false,
                init_error: :library_not_found,
                error_detail: detail
              }} = Viplite.driver_info(npu)

      assert is_binary(detail) and byte_size(detail) > 0

      assert {:error, %Error{reason: :library_not_found, message: err_msg}} =
               Viplite.load_network(npu, <<"VPMN", 0::32>>)

      assert is_binary(err_msg) and byte_size(err_msg) > 0

      assert {:error, %Error{reason: :library_not_found}} =
               Viplite.load_network_file(npu, "/tmp/missing.nb")

      assert :ok = Viplite.stop(npu)

      # Multi-candidate directory search (3 candidates failing sequentially) exercises dlerror() copy safety
      empty_dir =
        Path.join(System.tmp_dir!(), "viplite_empty_#{System.unique_integer([:positive])}")

      File.mkdir_p!(empty_dir)

      try do
        {:ok, npu2} = Viplite.start_link(library_path: empty_dir)

        assert {:ok,
                %DriverInfo{
                  loaded: false,
                  init_error: :library_not_found,
                  error_detail: multi_detail
                }} = Viplite.driver_info(npu2)

        assert is_binary(multi_detail) and byte_size(multi_detail) > 0
        assert :ok = Viplite.stop(npu2)
      after
        File.rm_rf(empty_dir)
      end
    end
  end

  describe "real viplite_port dlopen against compiled mock VIPLite 2.0 ABI library" do
    setup do
      tmp_dir = Path.join(System.tmp_dir!(), "viplite_test_#{System.unique_integer([:positive])}")
      File.mkdir_p!(tmp_dir)

      ext = if :os.type() == {:unix, :darwin}, do: "dylib", else: "so"
      lib_path = Path.join(tmp_dir, "libmock_viplite.#{ext}")
      src_path = Path.expand("../support/mock_viplite_lib.c", __DIR__)

      flags =
        if :os.type() == {:unix, :darwin} do
          [
            "-std=c11",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-dynamiclib",
            "-o",
            lib_path,
            src_path
          ]
        else
          [
            "-std=c11",
            "-O2",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-shared",
            "-fPIC",
            "-o",
            lib_path,
            src_path
          ]
        end

      cc = System.get_env("CC") || "cc"
      {output, status} = System.cmd(cc, flags, stderr_to_stdout: true)
      assert status == 0, "Failed to compile mock VIPLite library: #{output}"

      on_exit(fn -> File.rm_rf(tmp_dir) end)
      %{tmp_dir: tmp_dir, lib_path: lib_path}
    end

    test "executes full lifecycle, ABI safety variants, and FIFO non-hang check",
         %{tmp_dir: tmp_dir, lib_path: lib_path} do
      assert Viplite.available?(library_path: lib_path) == true

      {:ok, npu} = Viplite.start_link(library_path: lib_path)

      assert {:ok, %{loaded: false, protocol_version: 1}} = Viplite.ping(npu)

      expected_dmabuf = :os.type() == {:unix, :linux}

      assert {:ok,
              %DriverInfo{
                loaded: true,
                library_path: ^lib_path,
                version: 0x00020003,
                version_tuple: {2, 0, 3},
                cid: 0x1000003B,
                device_count: 1,
                core_counts: [1],
                dmabuf_supported: ^expected_dmabuf,
                init_error: nil
              }} = Viplite.driver_info(npu)

      assert {:ok, %{loaded: true, protocol_version: 1}} = Viplite.ping(npu)

      # Invalid NBG magic is cleanly rejected with VIPLite status and C diagnostic message
      assert {:error,
              %Error{
                reason: {:vip_error, :network_incompatible},
                vip_status: -10,
                message: "vip_create_network failed"
              }} = Viplite.load_network(npu, <<"BAD!", 0::32>>)

      # Load from memory bytes
      nbg_bytes = <<"VPMN", 1, 2, 3, 4, 5, 6, 7, 8>>

      assert {:ok, %Network{} = net} =
               Viplite.load_network(npu, nbg_bytes, hw_timeout: 5_000, device_index: 0)

      assert net.name == "mock_conv_fp16"
      assert net.memory_pool_size == 4096
      assert net.core_count == 1

      assert [
               %TensorSpec{
                 index: 0,
                 name: "input_0",
                 dims: [4, 2, 1, 1],
                 data_format: :uint8,
                 quant_format: :affine,
                 zero_point: 0,
                 byte_size: 8
               }
             ] = net.inputs

      assert_in_delta hd(net.inputs).scale, 0.0039215688, 1.0e-6

      assert [
               %TensorSpec{
                 index: 0,
                 name: "output_0",
                 dims: [8, 1],
                 data_format: :int8,
                 quant_format: :dfp,
                 fixed_point_pos: 4,
                 scale: 1.0,
                 byte_size: 8
               }
             ] = net.outputs

      assert {:ok, ^net} = Viplite.network_info(npu, net.id)

      # Run inference (single binary, list, and named map)
      input = <<0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77>>
      expected = <<0x5A, 0x4B, 0x78, 0x69, 0x1E, 0x0F, 0x3C, 0x2D>>

      assert {:ok, [^expected]} = Viplite.infer(npu, net, input)
      assert {:ok, [^expected]} = Viplite.infer(npu, net, [input])
      assert {:ok, [^expected]} = Viplite.infer(npu, net, %{"input_0" => input})

      assert {:ok,
              %InferenceResult{
                outputs: [^expected],
                inference_time_us: 24,
                total_cycles: 7635
              }} = Viplite.infer_with_stats(npu, net, [input])

      # Validation errors (both caller-side with %Network{} and C-side with raw integer ID)
      assert {:error, %Error{reason: :invalid_input_count}} = Viplite.infer(npu, net, [])

      assert {:error, %Error{reason: :invalid_input_size}} =
               Viplite.infer(npu, net, [<<1, 2, 3>>])

      assert {:error, %Error{reason: :invalid_input_count}} = Viplite.infer(npu, net.id, [])

      assert {:error, %Error{reason: :invalid_input_size, message: size_msg}} =
               Viplite.infer(npu, net.id, [<<1, 2, 3>>])

      assert size_msg =~ "expected 8 bytes"

      # AFFINE_SYMMETRIC (quant_format == 3) queries TF_SCALE and sets zero_point = 0
      assert {:ok, %Network{} = symm_net} = Viplite.load_network(npu, <<"VPMNSYMM">>)
      symm_in = Network.input(symm_net, 0)
      symm_out = Network.output(symm_net, 0)
      assert symm_in.quant_format == :affine_symmetric
      assert symm_in.zero_point == 0
      assert_in_delta symm_in.scale, 0.015625, 1.0e-6
      assert symm_out.quant_format == :affine_symmetric
      assert symm_out.zero_point == 0
      assert_in_delta symm_out.scale, 0.03125, 1.0e-6
      assert :ok = Viplite.unload_network(npu, symm_net)

      # Unprepared network failure MUST NOT call vip_finish_network (mock aborts if called)
      assert {:error, %Error{reason: {:vip_error, :invalid_network}, vip_status: -7}} =
               Viplite.load_network(npu, <<"VPMNPREP">>)

      # Oversized num_of_dims (> 6) MUST be rejected before VIP_BUFFER_PROP_SIZES_OF_DIMENSION
      assert {:error, %Error{reason: {:vip_error, :invalid_network}, vip_status: -7}} =
               Viplite.load_network(npu, <<"VPMNBDIM">>)

      # Long network/tensor names (> 128 bytes) and 4-byte CORE_COUNT must not smash stack
      assert {:ok, %Network{name: long_name} = long_net} =
               Viplite.load_network(npu, <<"VPMNLONG">>)

      assert byte_size(long_name) == 255
      assert :ok = Viplite.unload_network(npu, long_net)

      assert {:ok, %Network{core_count: 2} = cor4_net} = Viplite.load_network(npu, <<"VPMNCOR4">>)
      assert :ok = Viplite.unload_network(npu, cor4_net)

      # Load from regular file
      nb_file = Path.join(tmp_dir, "test_model.nb")
      File.write!(nb_file, nbg_bytes)
      assert {:ok, %Network{id: id2} = net2} = Viplite.load_network_file(npu, nb_file)
      assert id2 != net.id
      assert {:ok, [^expected]} = Viplite.infer(npu, net2, [input])

      # FIFO (named pipe) MUST fail immediately with :file_io_error and never hang worker
      fifo_path = Path.join(tmp_dir, "trap.fifo")
      {_, 0} = System.cmd("mkfifo", [fifo_path])

      assert {:error, %Error{reason: :file_io_error, message: fifo_msg}} =
               Viplite.load_network_file(npu, fifo_path, timeout: 1_000)

      assert fifo_msg =~ "not a regular file"

      # Missing file error
      assert {:error, %Error{reason: :file_io_error}} =
               Viplite.load_network_file(npu, Path.join(tmp_dir, "does_not_exist.nb"))

      # Worker still healthy after all edge cases; unload both networks
      assert :ok = Viplite.unload_network(npu, net)
      assert {:error, %Error{reason: :network_not_found}} = Viplite.infer(npu, net, [input])
      assert :ok = Viplite.unload_network(npu, net2)
      assert {:error, %Error{reason: :network_not_found}} = Viplite.unload_network(npu, net2)

      assert :ok = Viplite.stop(npu)
    end

    test "reloads declarative models and rejects stale handles after real worker kill under Supervisor",
         %{tmp_dir: tmp_dir, lib_path: lib_path} do
      nb_file = Path.join(tmp_dir, "supervised.nb")
      File.write!(nb_file, <<"VPMN", 1, 2, 3, 4>>)
      name = :"viplite_real_sup_#{System.unique_integer([:positive])}"

      {:ok, sup} =
        Supervisor.start_link(
          [
            {Viplite,
             name: name, library_path: lib_path, models: [detector: {nb_file, timeout_ms: 5_000}]}
          ],
          strategy: :one_for_one
        )

      assert {:ok, %{detector: %Network{} = old_net}} = Viplite.models(name)
      input = <<0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77>>
      expected = <<0x5A, 0x4B, 0x78, 0x69, 0x1E, 0x0F, 0x3C, 0x2D>>
      assert {:ok, [^expected]} = Viplite.infer(name, :detector, input)

      pid_before = Process.whereis(name)
      Process.exit(pid_before, :kill)
      wait_for_restart(name, pid_before, 50)

      assert {:error, %Error{reason: :stale_network}} = Viplite.infer(name, old_net, input)
      assert {:ok, [^expected]} = Viplite.infer(name, :detector, input)

      Supervisor.stop(sup)
    end

    test "resolves libNBGlinker.so when library_path points to a directory and exercises DMA-BUF over SCM_RIGHTS",
         %{tmp_dir: tmp_dir, lib_path: lib_path} do
      dir = Path.join(tmp_dir, "vendor_dir")
      File.mkdir_p!(dir)
      target = Path.join(dir, "libNBGlinker.so")
      File.cp!(lib_path, target)

      {:ok, npu} = Viplite.start_link(library_path: dir)

      assert {:ok, %DriverInfo{loaded: true, library_path: ^target, version_tuple: {2, 0, 3}}} =
               Viplite.driver_info(npu)

      {:ok, net} = Viplite.load_network(npu, <<"VPMN", 1, 2, 3, 4>>)
      input = <<0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77>>
      expected = <<0x5A, 0x4B, 0x78, 0x69, 0x1E, 0x0F, 0x3C, 0x2D>>

      if :os.type() == {:unix, :linux} do
        in_path = Path.join(tmp_dir, "dmabuf_in.bin")
        out_path = Path.join(tmp_dir, "dmabuf_out.bin")
        File.write!(in_path, input)
        File.write!(out_path, :binary.copy(<<0>>, 8))

        {:ok, in_file} = :file.open(in_path, [:read, :write, :raw, :binary])
        {:ok, out_file} = :file.open(out_path, [:read, :write, :raw, :binary])

        try do
          in_fd = find_proc_fd!(in_path)
          out_fd = find_proc_fd!(out_path)

          # 1. Mixed DMA-BUF input (struct/map descriptor) + binary output
          assert {:ok,
                  %InferenceResult{
                    outputs: [^expected],
                    inference_time_us: 24,
                    total_cycles: 7635
                  }} = Viplite.infer_dmabuf(npu, net, [%{fd: in_fd, size: 8}], [:binary])

          # 2. Mixed binary input + DMA-BUF output
          assert {:ok, %InferenceResult{outputs: [:dmabuf]}} =
                   Viplite.infer_dmabuf(npu, net, input, {:dmabuf, out_fd, 8})

          assert File.read!(out_path) == expected

          # 3. Full DMA-BUF input + DMA-BUF output (using string-keyed map descriptor)
          File.write!(out_path, :binary.copy(<<0>>, 8))

          assert {:ok, %InferenceResult{outputs: [:dmabuf]}} =
                   Viplite.infer_dmabuf(
                     npu,
                     net,
                     %{"fd" => in_fd, "size" => 8},
                     %{fd: out_fd, size: 8}
                   )

          assert File.read!(out_path) == expected

          # 4. lseek size guard: declared size exceeds real fd size -> clean error & channel stays synced
          assert {:error, %Error{reason: :invalid_input_size}} =
                   Viplite.infer_dmabuf(npu, net, {:dmabuf, in_fd, 4096}, :binary)

          # 5. Bad fd -> sendmsg fails cleanly without desynchronizing worker
          assert {:error, %Error{reason: :dmabuf_failed}} =
                   Viplite.infer_dmabuf(npu, net, {:dmabuf, 999_999, 8}, :binary)

          # 6. Subsequent DMA-BUF inference still works cleanly!
          assert {:ok, %InferenceResult{outputs: [^expected]}} =
                   Viplite.infer_dmabuf(npu, net, {:dmabuf, in_fd, 8}, :binary)
        after
          :file.close(in_file)
          :file.close(out_file)
        end
      else
        assert {:error, %Error{reason: :not_supported}} =
                 Viplite.infer_dmabuf(npu, net, [{3, 8}], [{4, 8}])
      end

      assert :ok = Viplite.stop(npu)
    end

    test "terminates hung port OS process with SIGTERM/SIGKILL escalation on timeout", %{
      tmp_dir: tmp_dir
    } do
      Process.flag(:trap_exit, true)
      script_path = Path.join(tmp_dir, "hung_port.sh")
      pid_file = Path.join(tmp_dir, "hung.pid")

      File.write!(script_path, """
      #!/bin/sh
      trap '' TERM
      echo $$ > "#{pid_file}"
      while true; do
        sleep 1
      done
      """)

      File.chmod!(script_path, 0o755)

      capture_log(fn ->
        {:ok, pid} = Viplite.start_link(port_executable: script_path, request_timeout: 150)
        wait_for_file(pid_file, 30)
        hung_os_pid = pid_file |> File.read!() |> String.trim()

        assert {:error, %Error{reason: :timeout}} = Viplite.ping(pid)
        assert_receive {:EXIT, ^pid, :port_timeout}, 2_000

        # Confirm the hung OS process that ignored SIGTERM was killed via SIGKILL
        Process.sleep(50)
        {_, status} = System.cmd("kill", ["-0", hung_os_pid], stderr_to_stdout: true)
        assert status != 0
      end)
    end
  end

  defp find_proc_fd!(target_path) do
    File.ls!("/proc/self/fd")
    |> Enum.find_value(fn entry ->
      case File.read_link("/proc/self/fd/#{entry}") do
        {:ok, ^target_path} -> String.to_integer(entry)
        _ -> nil
      end
    end) || raise "Could not locate open fd for #{target_path}"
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

  defp wait_for_file(_path, 0), do: flunk("pid file did not appear")

  defp wait_for_file(path, tries) do
    if File.regular?(path) and byte_size(File.read!(path)) > 0 do
      :ok
    else
      Process.sleep(20)
      wait_for_file(path, tries - 1)
    end
  end
end
