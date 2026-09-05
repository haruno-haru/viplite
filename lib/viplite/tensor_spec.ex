defmodule Viplite.TensorSpec do
  @moduledoc """
  Metadata describing a single VIPLite network input or output tensor.

  ## Dimension Order

  VeriSilicon VIPLite reports `dims` in innermost-first order (`[W, H, C, N]` for a 4D
  image tensor), which is the reverse of standard row-major NCHW tensor libraries such as
  `Nx` and PyTorch (`{N, C, H, W}`). Use `nx_shape/1` to obtain the reversed tuple shape
  ready for `Nx.reshape/2`.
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
    scale: 1.0,
    zero_point: 0
  ]

  @doc """
  Returns the total number of logical elements defined by `spec.dims`.
  """
  @spec element_count(t()) :: non_neg_integer()
  def element_count(%__MODULE__{dims: dims}), do: Tensor.element_count(dims)

  @doc """
  Returns the row-major shape tuple (`{N, C, H, W}` for a 4D `[W, H, C, N]` VIPLite tensor)
  suitable for `Nx.reshape/2`.
  """
  @spec nx_shape(t()) :: tuple()
  def nx_shape(%__MODULE__{dims: dims}) do
    dims
    |> Enum.reverse()
    |> List.to_tuple()
  end

  @doc """
  Returns `true` when the tensor uses fixed-point or affine quantization (`quant_format != :none`).
  """
  @spec quantized?(t()) :: boolean()
  def quantized?(%__MODULE__{quant_format: quant_format}), do: quant_format != :none

  defimpl Inspect do
    import Inspect.Algebra

    def inspect(%Viplite.TensorSpec{} = spec, opts) do
      quant_part =
        case spec.quant_format do
          :none ->
            ""

          :dfp ->
            " dfp(fl=#{spec.fixed_point_pos})"

          :affine ->
            " affine(scale=#{spec.scale}, zp=#{spec.zero_point})"

          :affine_symmetric ->
            " affine_symmetric(scale=#{spec.scale})"

          other ->
            " quant=#{Kernel.inspect(other)}"
        end

      concat([
        "#Viplite.TensorSpec<",
        Integer.to_string(spec.index),
        " ",
        to_doc(spec.name, opts),
        " ",
        to_doc(spec.dims, opts),
        " ",
        to_doc(spec.data_format, opts),
        quant_part,
        " ",
        Integer.to_string(spec.byte_size),
        "B>"
      ])
    end
  end
end
