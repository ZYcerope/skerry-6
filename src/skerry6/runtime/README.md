# Runtime

Device, memory, and native backend support.

| File | Role |
|---|---|
| `accelerators.py` | Detects optional accelerators and libraries |
| `backends.py` | Backend selection and capability reports |
| `batching.py` | Batch size helpers |
| `buffers.py` | Buffer views and validation |
| `cppbridge.py` | ctypes bridge to the native C++ library |
| `device.py` | CPU and CUDA device selection |
| `memory.py` | Memory budget checks |
| `native.py` | Native library discovery and loading |
