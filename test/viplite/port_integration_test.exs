defmodule Viplite.PortIntegrationTest do
  use ExUnit.Case, async: false

  alias Viplite.{DriverInfo, InferenceResult, Network, TensorSpec}

  describe "real viplite_port without vendor shared library" do
    test "reports unloaded driver and returns :library_not_found gracefully" do
      {:ok, npu} = Viplite.start_link(library_path: "/nonexistent/path/libVIPlite.so")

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
                init_error: :library_not_found
              }} = Viplite.driver_info(npu)

      assert {:error, :library_not_found} = Viplite.load_network(npu, <<"VPMN", 0::32>>)
      assert {:error, :library_not_found} = Viplite.load_network_file(npu, "/tmp/missing.nb")

      assert :ok = Viplite.stop(npu)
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

    test "executes full driver_info, load_network, infer, and unload lifecycle with stdout isolation",
         %{tmp_dir: tmp_dir, lib_path: lib_path} do
      {:ok, npu} = Viplite.start_link(library_path: lib_path)

      assert {:ok, %{loaded: false, protocol_version: 1}} = Viplite.ping(npu)

      assert {:ok,
              %DriverInfo{
                loaded: true,
                library_path: ^lib_path,
                version: 0x00020003,
                version_tuple: {2, 0, 3},
                cid: 0x1000003B,
                device_count: 1,
                core_counts: [1],
                dmabuf_supported: true,
                init_error: nil
              }} = Viplite.driver_info(npu)

      assert {:ok, %{loaded: true, protocol_version: 1}} = Viplite.ping(npu)

      # Invalid NBG magic is cleanly rejected with VIPLite status
      assert {:error, {:vip_error, -10, :network_incompatible}} =
               Viplite.load_network(npu, <<"BAD!", 0::32>>)

      # Load from memory bytes
      nbg_bytes = <<"VPMN", 1, 2, 3, 4, 5, 6, 7, 8>>

      assert {:ok, %Network{} = net} =
               Viplite.load_network(npu, nbg_bytes, timeout_ms: 5_000, device_index: 0)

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
                 byte_size: 8
               }
             ] = net.outputs

      assert {:ok, ^net} = Viplite.network_info(npu, net.id)

      # Run inference (mock XORs input bytes with 0x5A)
      input = <<0x00, 0x11, 0x22, 0x33, 0x44, 0x55, 0x66, 0x77>>
      expected = <<0x5A, 0x4B, 0x78, 0x69, 0x1E, 0x0F, 0x3C, 0x2D>>

      assert {:ok, [^expected]} = Viplite.infer(npu, net, [input])

      assert {:ok,
              %InferenceResult{
                outputs: [^expected],
                inference_time_us: 24,
                total_cycles: 7635
              }} = Viplite.infer_with_stats(npu, net, [input])

      # Validation errors from real C port worker
      assert {:error, :invalid_input_count} = Viplite.infer(npu, net, [])
      assert {:error, :invalid_input_size} = Viplite.infer(npu, net, [<<1, 2, 3>>])

      # Load from file
      nb_file = Path.join(tmp_dir, "test_model.nb")
      File.write!(nb_file, nbg_bytes)
      assert {:ok, %Network{id: id2} = net2} = Viplite.load_network_file(npu, nb_file)
      assert id2 != net.id
      assert {:ok, [^expected]} = Viplite.infer(npu, net2, [input])

      # Missing file error
      assert {:error, :file_io_error} =
               Viplite.load_network_file(npu, Path.join(tmp_dir, "does_not_exist.nb"))

      # Unload both networks
      assert :ok = Viplite.unload_network(npu, net)
      assert {:error, :network_not_found} = Viplite.infer(npu, net, [input])
      assert :ok = Viplite.unload_network(npu, net2)
      assert {:error, :network_not_found} = Viplite.unload_network(npu, net2)

      assert :ok = Viplite.stop(npu)
    end

    test "resolves libNBGlinker.so when library_path points to a directory", %{
      tmp_dir: tmp_dir,
      lib_path: lib_path
    } do
      dir = Path.join(tmp_dir, "vendor_dir")
      File.mkdir_p!(dir)
      target = Path.join(dir, "libNBGlinker.so")
      File.cp!(lib_path, target)

      {:ok, npu} = Viplite.start_link(library_path: dir)

      assert {:ok, %DriverInfo{loaded: true, library_path: ^target, version_tuple: {2, 0, 3}}} =
               Viplite.driver_info(npu)

      if :os.type() != {:unix, :linux} do
        assert {:error, :not_supported} = Viplite.infer_dmabuf(npu, 1, [{3, 8}], [{4, 8}])
      end

      assert :ok = Viplite.stop(npu)
    end
  end
end
