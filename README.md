# Viplite

Process-isolated VeriSilicon VIPLite NPU runtime for Elixir on Linux.

`Viplite` runs all calls into proprietary VeriSilicon VIPLite shared libraries
(`libNBGlinker.so` on VIPLite 2.x or `libVIPlite.so` on VIPLite 1.x) inside a dedicated
OS worker process (`priv/viplite_port`) supervised by an Elixir `GenServer`.

## Architecture

- **Crash isolation**: Proprietary vendor code never loads inside the BEAM VM. If the vendor
  driver faults or hangs, only `viplite_port` exits and your OTP supervisor restarts a clean
  worker. Stale `%Viplite.Network{}` handles from previous worker instances fail safely with
  `:stale_network`.
- **Zero link-time vendor dependencies**: `priv/viplite_port` resolves `libNBGlinker.so`
  (VIPLite 2.x) or `libVIPlite.so` (VIPLite 1.x) dynamically at runtime via `dlopen(3)` with
  `RTLD_LAZY | RTLD_LOCAL`. It compiles cleanly on standard Linux, macOS, and cross-compile
  toolchains with zero proprietary headers or `.so` files required at build time.
- **Stdout stream isolation**: On startup, `viplite_port` duplicates its RPC channel away
  from `STDOUT_FILENO` so `printf()` banners emitted by vendor HAL libraries never corrupt
  the `{:packet, 4}` length-prefixed binary framing.
- **Zero-copy DMA-BUF over `AF_UNIX` `SCM_RIGHTS`**: On Linux, `Viplite.infer_dmabuf/5`
  passes DMA-BUF file descriptors securely over a private Unix domain socket and supports
  mixing DMA-BUF and binary tensors per input and output (for example, camera DMA-BUF input
  with small binary detection output).
- **Pure-Elixir tensor codecs & fast binary paths**: `Viplite.Tensor` implements IEEE-754
  `:fp16`, `:bf16`, `:fp32`, `:fp64`, integer dtypes (`:uint8`, `:int8`, `:uint16`, `:int16`,
  `:int32`, `:uint32`, `:int64`, `:uint64`, `:bool8`), and VIPLite `:dfp`, `:affine`, and
  `:affine_symmetric` quantization, plus zero-list `quantize_binary/3` and `dequantize_binary/3`
  fast paths for `Nx` and camera pipelines.
- **Standard Linux & embedded Linux portable**: Works identically across Debian, Ubuntu,
  Armbian, Alpine, Buildroot, and Yocto systems running on VeriSilicon VIP9000 platforms
  with `/dev/vipcore`.

## Installation

Add `viplite` to your list of dependencies in `mix.exs`:

```elixir
def deps do
  [
    {:viplite, "~> 0.1.0"}
  ]
end
```

## Quick Start

```elixir
{:ok, npu} = Viplite.start_link()

{:ok, info} = Viplite.driver_info(npu)
# #Viplite.DriverInfo<loaded: true, v2.0.3, cid: 0x1000003B, devices: 1, cores: [1], dmabuf: true>

{:ok, net} = Viplite.load_network_file(npu, "/opt/models/model.nb")

input_spec = Viplite.Network.input(net, 0)
output_spec = Viplite.Network.output(net, 0)

{:ok, input_bin} = Viplite.Tensor.quantize_binary(f32_input_bin, input_spec)
{:ok, [output_bin]} = Viplite.infer(npu, net, input_bin)
{:ok, f32_output_bin} = Viplite.Tensor.dequantize_binary(output_bin, output_spec)

:ok = Viplite.unload_network(npu, net)
```

## Supervision & Declarative Models

`Viplite` provides `child_spec/1` and optional declarative `:models` for automatic loading
and supervisor restart recovery:

```elixir
children = [
  {Viplite,
   name: MyApp.NPU,
   library_path: "/usr/lib/libNBGlinker.so",
   models: [
     yolo: "/opt/models/yolov8n.nb",
     cls: {"/opt/models/mobilenet.nb", hw_timeout: 5_000}
   ]}
]

Supervisor.start_link(children, strategy: :one_for_one)

{:ok, [out]} = Viplite.infer(MyApp.NPU, :yolo, input_bin)
```

## Library Resolution Order

When `:library_path` (or the `VIPLITE_LIB_PATH` environment variable) is set:

1. If it points to a shared library file, `viplite_port` opens that exact path (and
   cumulatively pre-opens companion `libVIPhal.so` and `libVIPuser.so` from the same
   directory if needed, while also propagating the directory in `LD_LIBRARY_PATH`).
2. If it points to a directory, `viplite_port` searches `libNBGlinker.so`, `libVIPlite.so`,
   and `libviplite.so` inside that directory.

When unset, `viplite_port` searches:

1. `libNBGlinker.so` (VIPLite 2.x)
2. `libVIPlite.so` (VIPLite 1.x)
3. `/usr/lib`, `/usr/lib/aarch64-linux-gnu`, `/usr/lib/arm-linux-gnueabihf`,
   `/usr/lib/x86_64-linux-gnu`, and `/usr/local/lib` for both `libNBGlinker.so` and
   `libVIPlite.so`.

If no vendor library is present, `Viplite.driver_info/1` returns
`{:ok, %Viplite.DriverInfo{loaded: false, init_error: :library_not_found}}` and
`Viplite.load_network/2` returns `{:error, %Viplite.Error{reason: :library_not_found}}`.

## License

MIT License. See [LICENSE](LICENSE).
