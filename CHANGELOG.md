# Changelog

Notable changes to Symbo are recorded here. This file tracks repository changes; it
is not a statement that a package release has been published.

## Unreleased

- Hardened `SymboSerializer.deserialize_tensor` against malformed or hostile
  metadata: validates the payload type, name, shape, rank, size, and element count
  before allocating; rejects mismatched or non-string element data; wraps invalid
  element expressions in `SerializationError` with their flat index.
- Added a one-million-element cap for tensor deserialization to bound object-array
  allocation. Use Arrow/columnar storage for larger datasets.
- Standardized bytes-like input checking and corrupt MessagePack error reporting.
- Added regression coverage for malformed JSON tensor metadata and expression
  payloads.
- Kept the package version at `0.2.0`; this maintenance pass does not imply a
  release or alter the public API.
