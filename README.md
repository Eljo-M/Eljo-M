![Eljo Mustafaj — GPU kernels, compilers and ML systems](assets/reduction.svg)

I build compilers and GPU kernels, then check their results against simpler reference code. In [AXIOM](https://github.com/Eljo-M/axiom), I traced a GPU arithmetic error to a single pair of 16-bit inputs and tested a fix that widens the sum.

### Selected open source work

| Project | What I proposed and tested |
| :--- | :--- |
| **[Meta Faiss](https://github.com/facebookresearch/faiss/pull/6204)** | Gave each OpenMP worker its own vector decoding buffer. In a local comparison against serial decoding, mismatches dropped from **144 of 144 batches to zero**. |
| **[Microsoft ONNX Runtime](https://github.com/microsoft/onnxruntime/pull/35017)** | Prevented zero-point overflow in CUDA quantization and added regression cases for extreme values, NaNs and packed 4-bit output. |
| **[NVIDIA CCCL](https://github.com/NVIDIA/cccl/pull/13589)** | Used the x86-64 `PDEP` instruction to expand bits on CPUs with BMI2. Checked the implementation with GCC and Clang. |
| **[Prometheus](https://github.com/prometheus/prometheus/pull/21060)** | Reused a buffer across time series. Allocations per label lookup fell from **1,026 to 3** in the local index benchmark. |
| **[PyTorch TensorDict](https://github.com/pytorch/tensordict/pull/4340)** | Proposed support for `unbiased=` in `torch.var` and `torch.std`. The maintainer [credited my proposal in the merged fix](https://github.com/pytorch/tensordict/pull/4345). |

### Selected projects

- **[LatticeIR](https://github.com/Eljo-M/latticeir)** — A Rust compiler that fuses GPU row operations while preserving intermediate FP32 rounding.
- **[KernelBench-RL](https://github.com/Eljo-M/kernelbench-rl)** — Two Triton kernel case studies with reproducible correctness checks on an 8 GB laptop GPU.
- **[CONTINUUM](https://github.com/Eljo-M/continuum)** — Four-bit weight packing reduced parameter storage by **85%** in two classifiers. The experiments also measure prediction changes and unpacking costs.
