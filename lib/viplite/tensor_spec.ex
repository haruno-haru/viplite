defmodule Viplite.TensorSpec do
  @moduledoc """
  Metadata describing a single VIPLite network input or output tensor.
  """

  alias Viplite.Tensor

  @type t :: %__MODULE__{
          index: non_neg_integer(),
          name: String.t(),
          dims: [non_neg_integer()],
          data_format: Tensor.data_format(),
          quant_format: Tensor.quant_format(),
          fixed_point_pos: integer(),
          scale: float(),
          zero_point: integer(),
          byte_size: non_neg_integer()
        }

  @enforce_keys [:index, :name, :dims, :data_format, :quant_format, :byte_size]
  defstruct [
    :index,
    :name,
    :dims,
    :data_format,
    :quant_format,
    :byte_size,
    fixed_point_pos: 0,
    scale: 0.0,
    zero_point: 0
  ]

  @doc """
  Returns the total number of logical elements defined by `spec.dims`.
  """
  @spec element_count(t()) :: non_neg_integer()
  def element_count(%__MODULE__{dims: dims}), do: Tensor.element_count(dims)
end
