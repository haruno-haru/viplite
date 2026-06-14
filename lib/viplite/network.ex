defmodule Viplite.Network do
  @moduledoc """
  Handle and tensor metadata for a prepared VIPLite NBG network.
  """

  alias Viplite.TensorSpec

  @type t :: %__MODULE__{
          id: pos_integer(),
          name: String.t(),
          memory_pool_size: non_neg_integer(),
          core_count: non_neg_integer(),
          inputs: [TensorSpec.t()],
          outputs: [TensorSpec.t()]
        }

  @enforce_keys [:id, :inputs, :outputs]
  defstruct [
    :id,
    name: "",
    memory_pool_size: 0,
    core_count: 0,
    inputs: [],
    outputs: []
  ]
end
