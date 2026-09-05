defmodule Viplite.Status do
  @moduledoc """
  Maps VeriSilicon VIPLite driver status codes and port RPC error codes to Elixir terms
  and structured `%Viplite.Error{}` values.
  """

  alias Viplite.Error

  @type vip_reason ::
          :ok
          | :failure
          | :timeout
          | :invalid_arguments
          | :driver_not_initialized
          | :out_of_memory
          | :out_of_resource
          | :invalid_network
          | :not_supported
          | :io_error
          | :network_incompatible
          | :canceled
          | {:unknown, integer()}

  @type error_reason ::
          :library_not_found
          | :symbol_missing
          | {:init_failed, vip_reason()}
          | :invalid_request
          | :unknown_opcode
          | :network_not_found
          | :invalid_input_count
          | :invalid_input_size
          | :out_of_memory
          | {:vip_error, vip_reason()}
          | :not_supported
          | :dmabuf_failed
          | :network_limit_reached
          | :file_io_error
          | {:unknown_port_error, non_neg_integer()}

  @type port_error :: Error.t()

  @doc """
  Translates a numeric `vip_status_e` return value into a descriptive atom.
  """
  @spec from_vip_code(integer()) :: vip_reason()
  def from_vip_code(0), do: :ok
  def from_vip_code(-1), do: :failure
  def from_vip_code(-2), do: :timeout
  def from_vip_code(-3), do: :invalid_arguments
  def from_vip_code(-4), do: :driver_not_initialized
  def from_vip_code(-5), do: :out_of_memory
  def from_vip_code(-6), do: :out_of_resource
  def from_vip_code(-7), do: :invalid_network
  def from_vip_code(-8), do: :not_supported
  def from_vip_code(-9), do: :io_error
  def from_vip_code(-10), do: :network_incompatible
  def from_vip_code(-11), do: :not_supported
  def from_vip_code(-15), do: :canceled
  def from_vip_code(code) when is_integer(code), do: {:unknown, code}

  @doc """
  Translates a port response error code and optional VIPLite status into a semantic reason term.
  """
  @spec port_error_reason(non_neg_integer(), integer()) :: error_reason()
  def port_error_reason(1, _vip_status), do: :library_not_found
  def port_error_reason(2, _vip_status), do: :symbol_missing
  def port_error_reason(3, vip_status), do: {:init_failed, from_vip_code(vip_status)}
  def port_error_reason(4, _vip_status), do: :invalid_request
  def port_error_reason(5, _vip_status), do: :unknown_opcode
  def port_error_reason(6, _vip_status), do: :network_not_found
  def port_error_reason(7, _vip_status), do: :invalid_input_count
  def port_error_reason(8, _vip_status), do: :invalid_input_size
  def port_error_reason(9, _vip_status), do: :out_of_memory
  def port_error_reason(10, vip_status), do: {:vip_error, from_vip_code(vip_status)}
  def port_error_reason(11, _vip_status), do: :not_supported
  def port_error_reason(12, _vip_status), do: :dmabuf_failed
  def port_error_reason(13, _vip_status), do: :network_limit_reached
  def port_error_reason(14, _vip_status), do: :file_io_error
  def port_error_reason(code, _vip_status), do: {:unknown_port_error, code}

  @doc """
  Translates a port response error code, optional VIPLite status, and C diagnostic message
  into a structured `%Viplite.Error{}`.
  """
  @spec from_port_error(non_neg_integer(), integer(), String.t()) :: Error.t()
  def from_port_error(code, vip_status, msg) do
    reason = port_error_reason(code, vip_status)
    status_val = if code in [3, 10] or vip_status != 0, do: vip_status, else: nil
    Error.new(reason, status_val, msg)
  end

  @doc """
  Translates a `driver_info` readiness code into `nil` (ready) or a semantic reason term.
  """
  @spec readiness_error(non_neg_integer(), integer()) :: nil | error_reason()
  def readiness_error(0, _vip_status), do: nil
  def readiness_error(code, vip_status), do: port_error_reason(code, vip_status)
end
