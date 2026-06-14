defmodule Viplite.Status do
  @moduledoc """
  Maps VeriSilicon VIPLite driver status codes and port RPC error codes to Elixir atoms.
  """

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

  @type port_error ::
          :library_not_found
          | :symbol_missing
          | {:init_failed, vip_reason()}
          | :invalid_request
          | :unknown_opcode
          | :network_not_found
          | :invalid_input_count
          | :invalid_input_size
          | :out_of_memory
          | {:vip_error, integer(), vip_reason()}
          | :not_supported
          | :dmabuf_failed
          | :network_limit_reached
          | :file_io_error
          | {:unknown_port_error, non_neg_integer(), integer(), String.t()}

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
  Translates a port response error code and optional VIPLite status into a reason term.
  """
  @spec from_port_error(non_neg_integer(), integer(), String.t()) :: port_error()
  def from_port_error(1, _vip_status, _msg), do: :library_not_found
  def from_port_error(2, _vip_status, _msg), do: :symbol_missing
  def from_port_error(3, vip_status, _msg), do: {:init_failed, from_vip_code(vip_status)}
  def from_port_error(4, _vip_status, _msg), do: :invalid_request
  def from_port_error(5, _vip_status, _msg), do: :unknown_opcode
  def from_port_error(6, _vip_status, _msg), do: :network_not_found
  def from_port_error(7, _vip_status, _msg), do: :invalid_input_count
  def from_port_error(8, _vip_status, _msg), do: :invalid_input_size
  def from_port_error(9, _vip_status, _msg), do: :out_of_memory

  def from_port_error(10, vip_status, _msg),
    do: {:vip_error, vip_status, from_vip_code(vip_status)}

  def from_port_error(11, _vip_status, _msg), do: :not_supported
  def from_port_error(12, _vip_status, _msg), do: :dmabuf_failed
  def from_port_error(13, _vip_status, _msg), do: :network_limit_reached
  def from_port_error(14, _vip_status, _msg), do: :file_io_error
  def from_port_error(code, vip_status, msg), do: {:unknown_port_error, code, vip_status, msg}

  @doc """
  Translates a `driver_info` readiness code into `nil` (ready) or an error reason.
  """
  @spec readiness_error(non_neg_integer(), integer()) :: nil | port_error()
  def readiness_error(0, _vip_status), do: nil
  def readiness_error(code, vip_status), do: from_port_error(code, vip_status, "")
end
