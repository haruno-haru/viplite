defmodule Viplite.Error do
  @moduledoc """
  Structured error and exception returned by `Viplite` runtime operations.

  Preserves the semantic error `:reason` atom/tuple for pattern matching,
  the optional numeric VeriSilicon `:vip_status` return code, and the diagnostic
  `:message` produced by the worker or driver.
  """

  alias Viplite.Status

  @type reason ::
          Status.error_reason()
          | :stale_network
          | :timeout
          | :invalid_network_id
          | :invalid_inputs
          | :invalid_outputs
          | :invalid_options
          | :invalid_path
          | :invalid_dmabuf_descriptors
          | :frame_too_large
          | :malformed_response
          | :model_not_found
          | {:port_exited, term()}
          | {:req_id_mismatch, keyword()}

  @type t :: %__MODULE__{
          reason: reason(),
          vip_status: integer() | nil,
          message: String.t()
        }

  defexception [:reason, :vip_status, :message]

  @impl true
  def exception(opts) when is_list(opts) do
    reason = Keyword.fetch!(opts, :reason)
    vip_status = Keyword.get(opts, :vip_status)
    message = Keyword.get(opts, :message)
    new(reason, vip_status, message)
  end

  @doc """
  Builds a `%Viplite.Error{}` with a fallback diagnostic message when none is provided.
  """
  @spec new(reason(), integer() | nil, String.t() | nil) :: t()
  def new(reason, vip_status \\ nil, message \\ nil) do
    resolved_message =
      case message do
        msg when is_binary(msg) and byte_size(msg) > 0 -> msg
        _ -> default_message(reason, vip_status)
      end

    %__MODULE__{
      reason: reason,
      vip_status: vip_status,
      message: resolved_message
    }
  end

  defp default_message(:library_not_found, _), do: "VIPLite shared library not found"
  defp default_message(:symbol_missing, _), do: "Required VIPLite driver symbols missing"

  defp default_message({:init_failed, vip_reason}, vip_status) do
    "VIPLite driver initialization failed (#{inspect(vip_reason)}, status=#{inspect(vip_status)})"
  end

  defp default_message(:invalid_request, _), do: "Invalid VIPLite request"
  defp default_message(:unknown_opcode, _), do: "Unknown port RPC opcode"
  defp default_message(:network_not_found, _), do: "Network not found"
  defp default_message(:invalid_input_count, _), do: "Input tensor count mismatch"
  defp default_message(:invalid_input_size, _), do: "Input tensor byte size mismatch"
  defp default_message(:out_of_memory, _), do: "Out of memory"

  defp default_message({:vip_error, vip_reason}, vip_status) do
    "VIPLite driver error (#{inspect(vip_reason)}, status=#{inspect(vip_status)})"
  end

  defp default_message(:not_supported, _), do: "Operation not supported"
  defp default_message(:dmabuf_failed, _), do: "DMA-BUF transfer failed"
  defp default_message(:network_limit_reached, _), do: "Network or tensor limit reached"
  defp default_message(:file_io_error, _), do: "NBG file I/O error"
  defp default_message(:stale_network, _), do: "Network handle belongs to a stopped worker"
  defp default_message(:timeout, _), do: "VIPLite RPC timed out"
  defp default_message(:invalid_network_id, _), do: "Invalid network reference"
  defp default_message(:invalid_inputs, _), do: "Invalid inference inputs"
  defp default_message(:invalid_outputs, _), do: "Invalid inference outputs"
  defp default_message(:invalid_options, _), do: "Invalid options"
  defp default_message(:invalid_path, _), do: "Invalid filesystem path"
  defp default_message(:invalid_dmabuf_descriptors, _), do: "Invalid DMA-BUF descriptors"
  defp default_message(:frame_too_large, _), do: "RPC frame exceeds maximum 256 MiB limit"
  defp default_message(:malformed_response, _), do: "Malformed response from port worker"
  defp default_message(:model_not_found, _), do: "Named model not loaded"

  defp default_message({:port_exited, status}, _),
    do: "VIPLite port worker exited (#{inspect(status)})"

  defp default_message({:req_id_mismatch, details}, _),
    do: "Port RPC request ID mismatch (#{inspect(details)})"

  defp default_message(reason, nil), do: "VIPLite error: #{inspect(reason)}"

  defp default_message(reason, vip_status),
    do: "VIPLite error: #{inspect(reason)} (status=#{vip_status})"

  defimpl Inspect do
    import Inspect.Algebra

    def inspect(%Viplite.Error{reason: reason, vip_status: nil, message: msg}, opts) do
      concat([
        "#Viplite.Error<reason: ",
        to_doc(reason, opts),
        ", message: ",
        to_doc(msg, opts),
        ">"
      ])
    end

    def inspect(%Viplite.Error{reason: reason, vip_status: status, message: msg}, opts) do
      concat([
        "#Viplite.Error<reason: ",
        to_doc(reason, opts),
        ", vip_status: ",
        to_doc(status, opts),
        ", message: ",
        to_doc(msg, opts),
        ">"
      ])
    end
  end
end
