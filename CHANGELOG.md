# Changelog

## v0.3.1 22/12/2026

### Changed
- `view` requires a contiguous tensor and shares storage.
- `reshape` accepts non-contiguous tensors, copying when needed.
- Full-tensor `argmax` returns the logical row-major position.
- `set_item` takes a logical index and raises when it's out of range.
- `DataLoaderCSV` raises on a missing file, header or malformed row,
  label outside 0-9, row-count mismatch or `mb_size=0`.
- `Adam` rejects `None` and parameters without `requires_grad`.

### Fixed
- `max` and `argmax` with `axis=-1` no longer raise.
- `argmax(axis)` returns positions along the axis.
- Gradients for `max(axis)` go to the correct elements.
- `relu`, `leaky_relu`, `gelu`, `sigmoid`, `conv2d` and `maxpool2d`
  work on sliced and transposed tensors.
- Out-of-bounds gradient accesses with offset or sliced tensors.
- `softmax_cross_entropy` with `axis=-1`, including a heap overflow
  on non-contiguous inputs.
- `embedding` accepts tensor tokens from Python.
- `Adam` no longer crashes if its parameters are garbage-collected.
- Profiler labels for backward ops.


## v0.3.0 20/12/2026

### Added
- Apple SME matmul path (M4/M5 and later): single-threaded fp32 GEMM on the SME unit for
  `Tensor.matmul` and for both gradients in `backward_matmul`, including transposed operands.
  Chosen at run time (CPU check), falls back to the existing C++ kernels elsewhere.
  - `kelpy.sme_available()`, `kelpy.set_sme(bool)`, environment variable `KELPY_SME=0` to disable.
  - Build options `-DKELPY_SME=AUTO|ON|OFF` and `-DKELPY_SME_STUB=ON` (CI, plain C++ stand-ins).
- Op profiler: `kelpy.profile(True)`, `kelpy.profile_reset()`, `kelpy.profile_report()`
  (time per forward/backward op, optimizer step, and per-shape SME GEMM efficiency).
- `tests/` (pytest).

### Fixed
- Wrong gradients when a matmul parent was a non-contiguous view and the shapes hit one of the
  specialised 128-row backward kernels.
- `Tensor.data` / `.grads` of views (transpose, slices) returned raw storage instead of the
  tensor's elements in logical order.
- `matmul` on tensors with fewer than 2 dimensions read out of bounds; it now raises.
- Build failure with gcc (`collapse(2)` over imperfectly nested loops) and a latent data race in
  `matmul_kernel_atranspose`.
- `-ffast-math` could break `-inf` attention masks; the build now adds `-fno-finite-math-only`.

### Performance
- `Adam.step`: fused, vectorised and parallel for contiguous parameters (about 8x faster on the
  784-512-512-10 MNIST model).
- Broadcast `+` forward/backward processed row-wise instead of per-element coordinate walks.
- `relu` / `leaky_relu` forward and backward are branchless (about 10x faster).
- MNIST 784-512-512-10, batch 128, one epoch on an M5 MacBook Air: 9.4 s -> about 0.4 s.

### Behaviour notes
- `Adam` clips the global gradient norm to `max_norm=1.0` by default (unlike PyTorch's Adam);
  pass a large `max_norm` to disable.
- Clipping on contiguous parameters is now applied inside the update instead of rewriting the
  stored gradients, so `.grads` keeps the unclipped values after `step()`.
