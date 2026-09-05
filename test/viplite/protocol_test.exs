defmodule Viplite.ProtocolTest do
  use ExUnit.Case, async: true

  alias Viplite.{DriverInfo, Error, InferenceResult, Network, Protocol, TensorSpec}

  describe "request encoding and decoding" do
    test "round-trips all RPC opcodes including zero-copy iodata and mixed dmabuf" do
      assert {:ok, 1, {:ping}} = Protocol.encode_ping(1) |> Protocol.decode_request()

      assert {:ok, 2, {:driver_info}} =
               Protocol.encode_driver_info(2) |> Protocol.decode_request()

      mem_frame = Protocol.encode_load_network_memory(3, <<1, 2, 3, 4>>, 5_000, 0)
      assert is_list(mem_frame)

      assert {:ok, 3, {:load_network_memory, <<1, 2, 3, 4>>, 5_000, 0}} =
               Protocol.decode_request(mem_frame)

      assert {:ok, 4, {:load_network_memory, <<9>>, 0, nil}} =
               Protocol.encode_load_network_memory(4, <<9>>)
               |> Protocol.decode_request()

      assert {:ok, frame} = Protocol.encode_load_network_file(5, "/opt/model.nb", 1_000, nil)

      assert {:ok, 5, {:load_network_file, "/opt/model.nb", 1_000, nil}} =
               Protocol.decode_request(frame)

      assert {:error, %Error{reason: :invalid_path}} = Protocol.encode_load_network_file(5, "")

      assert {:error, %Error{reason: :invalid_path}} =
               Protocol.encode_load_network_file(5, "bad\0path")

      assert {:ok, 6, {:unload_network, 99}} =
               Protocol.encode_unload_network(6, 99) |> Protocol.decode_request()

      assert {:ok, 7, {:network_info, 99}} =
               Protocol.encode_network_info(7, 99) |> Protocol.decode_request()

      infer_frame = Protocol.encode_infer(8, 7, [<<1, 2>>, <<3, 4, 5>>])
      assert is_list(infer_frame)

      assert {:ok, 8, {:infer, 7, [<<1, 2>>, <<3, 4, 5>>]}} =
               Protocol.decode_request(infer_frame)

      dmabuf_inputs = [{:dmabuf, 10, 128}, {:binary, <<7, 8, 9>>}]
      dmabuf_outputs = [:binary, {:dmabuf, 11, 144}]
      assert Protocol.extract_dmabuf_fds(dmabuf_inputs, dmabuf_outputs) == [10, 11]

      dmabuf_frame = Protocol.encode_infer_dmabuf(9, 7, dmabuf_inputs, dmabuf_outputs)
      assert is_list(dmabuf_frame)

      assert {:ok, 9,
              {:infer_dmabuf, 7, 2, [{:dmabuf, 128}, {:binary, <<7, 8, 9>>}],
               [:binary, {:dmabuf, 144}]}} = Protocol.decode_request(dmabuf_frame)

      assert {:ok, 10, {:shutdown}} = Protocol.encode_shutdown(10) |> Protocol.decode_request()
      assert Protocol.decode_request(<<0xFF, 0, 0, 0, 1>>) == {:error, :malformed_request}
    end
  end

  describe "response decoding" do
    test "decodes ping and driver_info payloads" do
      ping_resp = <<0::8, 11::32, 1::8, 1::32>>

      assert {:ok, 11, %{loaded: true, protocol_version: 1}} =
               Protocol.decode_response(:ping, ping_resp)

      lib = "libNBGlinker.so"

      info_resp =
        <<0::8, 12::32, 1::8, 0::8, 0::signed-32, byte_size(lib)::16, lib::binary, 0::16,
          0x00020003::32, 0x1000003B::32, 1::32, 1::32, 1::8>>

      assert {:ok, 12,
              %DriverInfo{
                loaded: true,
                library_path: "libNBGlinker.so",
                version: 0x00020003,
                version_tuple: {2, 0, 3},
                cid: 0x1000003B,
                device_count: 1,
                core_counts: [1],
                dmabuf_supported: true,
                init_error: nil,
                error_detail: nil
              } = info} = Protocol.decode_response(:driver_info, info_resp)

      assert inspect(info) =~ "v2.0.3"
      assert inspect(info) =~ "0x1000003B"
    end

    test "decodes network metadata, inference results, and mixed dmabuf results" do
      net_name = "tiny_conv"
      in_name = "in0"
      out_name = "out0"

      net_resp =
        <<0::8, 20::32, 3::32, byte_size(net_name)::16, net_name::binary, 0::32, 1::32, 1::32,
          byte_size(in_name)::16, in_name::binary, 4::8, 8::32, 8::32, 1::32, 1::32, 1::32, 0::32,
          0::signed-32, 1.0::float-big-32, 0::signed-32, 128::32, 1::32, byte_size(out_name)::16,
          out_name::binary, 4::8, 6::32, 6::32, 2::32, 1::32, 1::32, 0::32, 0::signed-32,
          1.0::float-big-32, 0::signed-32, 144::32>>

      assert {:ok, 20,
              %Network{
                id: 3,
                name: "tiny_conv",
                memory_pool_size: 0,
                core_count: 1,
                inputs: [
                  %TensorSpec{
                    name: "in0",
                    dims: [8, 8, 1, 1],
                    data_format: :fp16,
                    scale: 1.0,
                    byte_size: 128
                  }
                ],
                outputs: [
                  %TensorSpec{
                    name: "out0",
                    dims: [6, 6, 2, 1],
                    data_format: :fp16,
                    scale: 1.0,
                    byte_size: 144
                  }
                ]
              } = net} = Protocol.decode_response(:load_network_memory, net_resp)

      assert Network.input(net, 0) == Network.input(net, "in0")
      assert Network.output(net, 0) == Network.output(net, "out0")
      assert Network.input(net, "missing") == nil
      assert TensorSpec.nx_shape(Network.output(net, 0)) == {1, 2, 6, 6}
      assert TensorSpec.quantized?(Network.output(net, 0)) == false
      assert inspect(net) =~ "#Viplite.Network<id: 3"
      assert inspect(Network.input(net, 0)) =~ "#Viplite.TensorSpec<0"

      infer_resp = <<0::8, 21::32, 24::32, 7635::32, 1::32, 4::32, 1, 2, 3, 4>>

      assert {:ok, 21,
              %InferenceResult{
                outputs: [<<1, 2, 3, 4>>],
                inference_time_us: 24,
                total_cycles: 7635
              } = res} = Protocol.decode_response(:infer, infer_resp)

      assert inspect(res) ==
               "#Viplite.InferenceResult<outputs: [<<4 bytes>>], time: 24us, cycles: 7635>"

      dmabuf_resp = <<0::8, 22::32, 19::32, 500::32, 2::32, 0::8, 3::32, 9, 8, 7, 1::8>>

      assert {:ok, 22,
              %InferenceResult{
                outputs: [<<9, 8, 7>>, :dmabuf],
                inference_time_us: 19,
                total_cycles: 500
              } = dmabuf_res} = Protocol.decode_response(:infer_dmabuf, dmabuf_resp)

      assert inspect(dmabuf_res) ==
               "#Viplite.InferenceResult<outputs: [<<3 bytes>>, :dmabuf], time: 19us, cycles: 500>"
    end

    test "decodes port errors into structured Viplite.Error preserving C messages" do
      msg = "libNBGlinker.so: cannot open shared object file"
      err_frame = <<1::8, 30::32, 0::signed-32, byte_size(msg)::16, msg::binary>>

      assert {:error, 30,
              %Error{reason: :library_not_found, vip_status: nil, message: ^msg} = err} =
               Protocol.decode_response(:load_network_memory, err_frame)

      assert Exception.message(err) == msg
      assert inspect(err) =~ "library_not_found"

      vip_msg = "vip_run_network failed"
      vip_err = <<10::8, 31::32, -2::signed-32, byte_size(vip_msg)::16, vip_msg::binary>>

      assert {:error, 31,
              %Error{reason: {:vip_error, :timeout}, vip_status: -2, message: ^vip_msg}} =
               Protocol.decode_response(:infer, vip_err)

      assert {:error, nil, %Error{reason: :malformed_response}} =
               Protocol.decode_response(:ping, <<1, 2>>)
    end
  end
end
