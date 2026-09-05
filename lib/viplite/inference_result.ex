defmodule Viplite.InferenceResult do
  @moduledoc """
  Output tensor payloads and hardware profiling counters returned by inference.

  For standard binary inference, `outputs` contains a list of raw little-endian tensor
  binaries matching `network.outputs`. For mixed DMA-BUF inference (`Viplite.infer_dmabuf/5`),
  output positions backed by caller DMA-BUF file descriptors are represented by `:dmabuf`,
  while binary output positions contain raw tensor binaries.
  """

  @type output :: binary() | :dmabuf

  @type t :: %__MODULE__{
          outputs: [output()],
          inference_time_us: non_neg_integer(),
          total_cycles: non_neg_integer()
        }

  @enforce_keys [:outputs]
  defstruct outputs: [],
            inference_time_us: 0,
            total_cycles: 0

  defimpl Inspect do
    import Inspect.Algebra

    def inspect(%Viplite.InferenceResult{} = res, _opts) do
      summaries =
        Enum.map_join(res.outputs, ", ", fn
          :dmabuf -> ":dmabuf"
          bin when is_binary(bin) -> "<<#{byte_size(bin)} bytes>>"
          other -> Kernel.inspect(other)
        end)

      concat([
        "#Viplite.InferenceResult<outputs: [",
        summaries,
        "], time: ",
        Integer.to_string(res.inference_time_us),
        "us, cycles: ",
        Integer.to_string(res.total_cycles),
        ">"
      ])
    end
  end
end
