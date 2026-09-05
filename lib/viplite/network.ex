defmodule Viplite.Network do
  @moduledoc """
  Handle and tensor metadata for a prepared VIPLite NBG network.

  Each `%Viplite.Network{}` carries a `worker_ref` tied to the `Viplite.Worker` instance
  that loaded it. If the worker restarts, passing a stale `%Viplite.Network{}` fails
  safely with `{:error, %Viplite.Error{reason: :stale_network}}` instead of aliasing a
  newly loaded model.
  """

  alias Viplite.TensorSpec

  @type t :: %__MODULE__{
          id: pos_integer(),
          worker_ref: reference() | nil,
          name: String.t(),
          memory_pool_size: non_neg_integer(),
          core_count: non_neg_integer(),
          inputs: [TensorSpec.t()],
          outputs: [TensorSpec.t()]
        }

  @enforce_keys [:id, :inputs, :outputs]
  defstruct [
    :id,
    :worker_ref,
    name: "",
    memory_pool_size: 0,
    core_count: 0,
    inputs: [],
    outputs: []
  ]

  @doc """
  Looks up an input `%Viplite.TensorSpec{}` by zero-based index or tensor name.
  """
  @spec input(t(), non_neg_integer() | String.t()) :: TensorSpec.t() | nil
  def input(%__MODULE__{inputs: inputs}, index) when is_integer(index) and index >= 0 do
    Enum.at(inputs, index)
  end

  def input(%__MODULE__{inputs: inputs}, name) when is_binary(name) do
    Enum.find(inputs, fn spec -> spec.name == name end)
  end

  def input(%__MODULE__{}, _), do: nil

  @doc """
  Looks up an output `%Viplite.TensorSpec{}` by zero-based index or tensor name.
  """
  @spec output(t(), non_neg_integer() | String.t()) :: TensorSpec.t() | nil
  def output(%__MODULE__{outputs: outputs}, index) when is_integer(index) and index >= 0 do
    Enum.at(outputs, index)
  end

  def output(%__MODULE__{outputs: outputs}, name) when is_binary(name) do
    Enum.find(outputs, fn spec -> spec.name == name end)
  end

  def output(%__MODULE__{}, _), do: nil

  defimpl Inspect do
    import Inspect.Algebra

    def inspect(%Viplite.Network{} = net, opts) do
      concat([
        "#Viplite.Network<id: ",
        Integer.to_string(net.id),
        ", name: ",
        to_doc(net.name, opts),
        ", inputs: ",
        Integer.to_string(length(net.inputs)),
        ", outputs: ",
        Integer.to_string(length(net.outputs)),
        ", pool: ",
        Integer.to_string(net.memory_pool_size),
        "B>"
      ])
    end
  end
end
