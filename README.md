# Viplite

Process-isolated VeriSilicon VIPLite NPU runtime for Elixir on Linux and Nerves.

`Viplite` runs all calls into proprietary VeriSilicon VIPLite shared libraries
(`libNBGlinker.so` on VIPLite 2.x or `libVIPlite.so` on VIPLite 1.x) inside a dedicated
OS worker process (`priv/viplite_port`) supervised by an Elixir `GenServer`.

## Architecture

- **Crash isolation**: Proprietary vendor code never loads inside the BEAM VM. If the vendor
  driver faults or hangs, only `viplite_port` exits and your OTP supervisor restarts a clean
  worker.
- **Zero link-time vendor dependencies**: `priv/viplite_port` resolves `libNBGlinker.so`
  (VIPLite 2.x) or `libVIPlite.so` (VIPLite 1.x) dynamically at runtime via `dlopen(3)` with
  `RTLD_LAZY | RTLD_LOCAL`. It compiles cleanly on standard Linux, macOS, and cross-compile
  toolchains with zero proprietary headers or `.so` files required at build time.
- **Stdout stream isolation**: On startup, `viplite_port` duplicates its RPC channel away
  from `STDOUT_FILENO` so `printf()` banners emitted by vendor HAL libraries never corrupt
  the `{:packet, 4}` length-prefixed binary framing.
- **Zero Nerves dependency**: Works identically on Armbian, Debian, Ubuntu, Orange Pi OS,
  and Nerves systems running on Allwinner A733, A523, T527, or any Linux VeriSilicon
  VIP9000 platform with `/dev/vipcore`.
- **Pure-Elixir tensor codecs**: `Viplite.Tensor` implements IEEE-754 `:fp16`, `:bf16`,
  `:fp32`, `:fp64`, integer dtypes (`:uint8`, `:int8`, `:uint16`, `:int16`, `:int32`,
  `:uint32`, `:int64`, `:uint64`, `:bool8`), and VIPLite dynamic fixed-point (`:dfp`) and
  asymmetric affine (`:affine`) quantization and dequantization.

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
# %Viplite.DriverInfo{
#   loaded: true,
#   library_path: "libNBGlinker.so",
#   version: 0x00020003,
#   version_tuple: {2, 0, 3},
#   cid: 0x1000003B,
#   device_count: 1,
#   core_counts: [1],
#   dmabuf_supported: true
# }

{:ok, net} = Viplite.load_network_file(npu, "/opt/models/model.nb")

[input_spec] = net.inputs
[output_spec] = net.outputs

{:ok, input_bin} = Viplite.Tensor.quantize(input_floats, input_spec)
{:ok, [output_bin]} = Viplite.infer(npu, net, [input_bin])
{:ok, output_floats} = Viplite.Tensor.dequantize(output_bin, output_spec)

:ok = Viplite.unload_network(npu, net)
```

## Supervision

`Viplite` provides `child_spec/1` for standard OTP supervision:

```elixir
children = [
  {Viplite, name: MyApp.NPU, library_path: "/usr/lib/libNBGlinker.so"}
]

Supervisor.start_link(children, strategy: :one_for_one)
```

## Library Resolution Order

When `:library_path` (or the `VIPLITE_LIB_PATH` environment variable) is set:

1. If it points to a shared library file, `viplite_port` opens that exact path (and
   pre-opens companion `libVIPhal.so` or `libVIPuser.so` from the same directory if needed).
2. If it points to a directory, `viplite_port` searches `libNBGlinker.so`, `libVIPlite.so`,
   and `libviplite.so` inside that directory.

When unset, `viplite_port` searches:

1. `libNBGlinker.so` (VIPLite 2.x, e.g., Allwinner A733)
2. `libVIPlite.so` (VIPLite 1.x)
3. `/usr/lib/libNBGlinker.so`, `/usr/lib/aarch64-linux-gnu/libNBGlinker.so`
4. `/usr/lib/libVIPlite.so`, `/usr/lib/aarch64-linux-gnu/libVIPlite.so`

If no vendor library is present, `Viplite.driver_info/1` returns
`{:ok, %Viplite.DriverInfo{loaded: false, init_error: :library_not_found}}` and
`Viplite.load_network/2` returns `{:error, :library_not_found}`.

## License

MIT License. See [LICENSE](LICENSE).
