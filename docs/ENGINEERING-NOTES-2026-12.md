# Engineering polish pass — 2026-12-13

## Scope and approach

A non-breaking review of package flow, input validation, serialization, public
packaging metadata, tests, and documentation. Changes were kept narrow; this pass
does not claim to certify every optional backend or every numerical algorithm for
production use.

## Changes made

### Tensor deserialization hardening

`SymboSerializer.deserialize_tensor` previously trusted serialized shape metadata,
allocated the tensor before checking whether the payload contained the expected
number of entries, and let malformed shapes or element expressions leak lower-level
exceptions. It now validates metadata and exact data cardinality before allocating,
requires bytes-like input and string expressions, reports invalid expression indices,
and limits restored tensors to 1,000,000 elements. This cap bounds object-array
allocation; larger data should be kept in a columnar format such as Arrow instead of
materialized as individual SymPy objects.

Regression cases cover non-object payloads, invalid rank/size, non-positive
shapes, mismatched data lengths, the allocation limit, non-bytes input, and unsafe
expression strings.

### Packaging and documentation

- Added `CHANGELOG.md` with an Unreleased entry for this maintenance work.
- Kept `pyproject.toml`, `symbo.__version__`, and installed distribution metadata at
  `0.2.0`; no version bump is warranted for this non-breaking pass.
- Added this engineering note. `AUDIT-2026-09.md` remains a dated historical audit,
  not a statement of the current code state; several issues discussed there have
  since been addressed (including perturbation substitution, pathfinding costs,
  Gröbner status handling, and curve-parameter validation).

## Verification

Run from the repository root with the `dev` extra installed:

```bash
python -m pytest -q
python -m ruff check .
python -m pip wheel --no-deps . --wheel-dir /tmp/symbo-wheel
```

During this pass, the complete suite passed (**521 passed, 6 skipped**) with the
core dependencies and MessagePack installed. Remaining skips were optional
Matplotlib, Torch, and PyArrow coverage. Targeted serialization tests passed (**27
passed, 2 skipped**; Arrow-only tests skipped because PyArrow was absent). Ruff and
bytecode compilation passed, and a wheel built successfully as
`symbo-0.2.0-py3-none-any.whl`. The module version and installed distribution
metadata both reported `0.2.0`.

## Remaining validation caveats

- Arrow decoding and all optional integrations are not validated in a core-only
  environment; CI's extras job should continue to cover those backends.
- The full `NanoTensor.full_perturbation` compatibility path is still documented in
  `HANDOFF.md` as fragile; prefer `SecondOrderPerturbation` for new work.
- The CI workflow is staged in `.ci/ci.yml`, not enabled under GitHub's active
  workflow directory. Release publication and tagging are separate maintainer
  actions; this pass did not change release identifiers.
