![Eljo Mustafaj — Machine learning systems, GPU kernels, compilers and numerical computing](assets/header.svg)

I build compilers and GPU kernels. In [AXIOM](https://github.com/Eljo-M/axiom), I traced a 16-bit arithmetic error to one input pair and checked the fix against a C reference across 24 GPU programs.

### Selected pull requests

<p align="center">
  <a href="https://github.com/facebookresearch/faiss/pull/6204"><img width="418" src="assets/faiss.svg" alt="Meta Faiss #6204. Giving each OpenMP worker its own decoding buffer reduced mismatched batches from 144 of 144 to zero in a local test."></a>
  <a href="https://github.com/prometheus/prometheus/pull/21060"><img width="418" src="assets/prometheus.svg" alt="Prometheus #21060. Reusing the offset buffer cut allocations per label lookup from 1,026 to 3 in a local benchmark."></a>
</p>

- **[Google DeepMind · Optax](https://github.com/google-deepmind/optax/pull/1976)** — Preserved small differences between large integer costs in two assignment solvers so rounding wouldn’t change which pairs they chose.
- **[Microsoft · ONNX Runtime](https://github.com/microsoft/onnxruntime/pull/35017)** — Fixed zero-point overflow in CUDA quantization and tested extreme values, NaNs and packed 4-bit output.
- **[NVIDIA · CCCL](https://github.com/NVIDIA/cccl/pull/13589)** — Used the x86-64 `PDEP` instruction for `bit_expand` on CPUs with BMI2. All 24 GCC and Clang test configurations passed locally.
- **[PyTorch · TensorDict](https://github.com/pytorch/tensordict/pull/4340)** — Proposed support for `unbiased=` in `torch.var` and `torch.std`. The maintainer [credited my proposal in the merged fix](https://github.com/pytorch/tensordict/pull/4345).

### Selected projects

- **[LatticeIR](https://github.com/Eljo-M/latticeir)** — A Rust compiler that fuses GPU row operations while preserving intermediate FP32 rounding.
- **[KernelBench-RL](https://github.com/Eljo-M/kernelbench-rl)** — Two Triton kernel case studies with reproducible correctness checks on an 8 GB laptop GPU.
- **[CONTINUUM](https://github.com/Eljo-M/continuum)** — Packed weights into four bits and measured the tradeoffs. Two classifiers used **85% fewer parameter bytes**.
