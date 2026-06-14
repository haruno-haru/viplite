defmodule Viplite.DriverInfo do
  @moduledoc """
  Runtime and hardware capability metadata reported by the VIPLite worker.
  """

  import Bitwise

  alias Viplite.Status

  @type version_tuple :: {non_neg_integer(), non_neg_integer(), non_neg_integer()}

  @type t :: %__MODULE__{
          loaded: boolean(),
          library_path: String.t() | nil,
          version: non_neg_integer(),
          version_tuple: version_tuple() | nil,
          cid: non_neg_integer(),
          device_count: non_neg_integer(),
          core_counts: [non_neg_integer()],
          dmabuf_supported: boolean(),
          init_error: Status.port_error() | nil,
          error_detail: String.t() | nil
        }

  defstruct loaded: false,
            library_path: nil,
            version: 0,
            version_tuple: nil,
            cid: 0,
            device_count: 0,
            core_counts: [],
            dmabuf_supported: false,
            init_error: nil,
            error_detail: nil

  @doc """
  Decodes a packed VIPLite numeric ABI version (such as `0x00020003`) into `{major, minor, patch}`.
  """
  @spec decode_version(non_neg_integer()) :: version_tuple() | nil
  def decode_version(0), do: nil

  def decode_version(version) when is_integer(version) and version > 0 do
    major = version >>> 16 &&& 0xFF
    minor = version >>> 8 &&& 0xFF
    patch = version &&& 0xFF
    {major, minor, patch}
  end
end
