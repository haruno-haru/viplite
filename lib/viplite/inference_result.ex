defmodule Viplite.InferenceResult do
  @moduledoc """
  Output tensor binaries and hardware profiling counters returned by inference.
  """

  @type t :: %__MODULE__{
          outputs: [binary()],
          inference_time_us: non_neg_integer(),
          total_cycles: non_neg_integer()
        }

  @enforce_keys [:outputs]
  defstruct outputs: [],
            inference_time_us: 0,
            total_cycles: 0
end
