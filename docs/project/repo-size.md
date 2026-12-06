# Repository size

Keep reproducible benchmarks and scientific tests; consolidate repeated machinery and shorten explanatory text.

## Current tree

Tracked files and lines of tracked text files on main (2026-12-03):

| Directory | Files | Lines |
| --- | ---: | ---: |
| `vmex/` | 83 | 69,764 |
| `tests/` | 142 | 57,800 |
| `docs/` | 127 | 18,239 |
| `examples/` | 155 | 25,922 |
| `benchmarks/` | 27 | 4,755 |

A full clone packs 51 MB of history; a shallow clone is 6.4 MB and a blobless clone with a checkout 11 MB.

## Guidelines

- Reuse solver and diagnostic kernels before adding new implementations.
- Combine tests with the same fixtures and purpose; retain independent numerical checks.
- Keep benchmark summaries and reproducible drivers in git; link large raw archives separately.
- Keep small shared modules when consolidation would duplicate logic or break imports. `_netcdf` serves three writers.

History rewrites and branch deletion require a separate maintainer decision.
