# Native Code

`native/` contains optional compiled engines used by Skerry-6.

| Path | Language | Purpose |
|---|---|---|
| `cpp/` | C++17 | Box grid index, IoU, greedy tracker matching, and C ABI bridge |

The Python package, Rust workspace, and C++ engine share the same correctness checks through parity tests. The Python paths remain the reference implementation.
