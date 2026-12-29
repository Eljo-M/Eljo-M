![Eljo Mustafaj — Machine learning systems, GPU kernels, compilers and numerical computing](assets/header.svg)

I build compilers and GPU kernels. In [**LatticeIR**](https://github.com/Eljo-M/latticeir), I fused a multiply-add and a second bias into one GPU launch while preserving the rounding step between them.

<p align="center">
  <a href="https://github.com/Eljo-M/latticeir"><img width="418" src="assets/latticeir.svg" alt="LatticeIR. Two GPU launches combined into one with FP32 rounding checked on 29 shapes."></a>
  <a href="https://github.com/Eljo-M/continuum"><img width="418" src="assets/continuum.svg" alt="CONTINUUM. Four-bit weight packing reduced parameter storage by about 85% on two classifiers."></a>
</p>

- **[LatticeIR benchmarks](https://github.com/Eljo-M/latticeir/blob/main/project/PAIR.md)** — Across eight shapes on an RTX 5060 Laptop GPU, two separate calls took 1.21–1.94× as long as the combined call, including validation and synchronization.
- **[CONTINUUM experiments](https://github.com/Eljo-M/continuum/blob/main/project/SCALING.md)** — Tested four-bit weights on 8,192 held-out positions. The largest accuracy drop was 0.22 percentage points. Dense FP32 CUDA Graphs still had higher throughput.
- **[KernelBench-RL](https://github.com/Eljo-M/kernelbench-rl)** — Adapted a 7B model with LoRA on an 8 GB laptop GPU and verified two generated Triton kernels against reference implementations.
- **[AXIOM](https://github.com/Eljo-M/axiom)** — Traced a 16-bit arithmetic mismatch to one input pair and checked a wider sum against a C reference across 24 GPU programs.

### Open source

I submitted these patches for review.

- **[Meta · Faiss](https://github.com/facebookresearch/faiss/pull/6204)** — Give each OpenMP worker its own buffer for parallel vector decoding.
- **[Google DeepMind · Optax](https://github.com/google-deepmind/optax/pull/1976)** — Preserve small differences between large integer costs in two assignment solvers.
- **[Microsoft · ONNX Runtime](https://github.com/microsoft/onnxruntime/pull/35017)** — Prevent CUDA quantization overflow and test packed 4-bit output.
- **[NVIDIA · CCCL](https://github.com/NVIDIA/cccl/pull/13589)** — Use the x86-64 `PDEP` instruction for `bit_expand` on CPUs with BMI2.
- **[Prometheus](https://github.com/prometheus/prometheus/pull/21060)** — Reuse a buffer to reduce allocations during label lookups.
- **[PyTorch · TensorDict](https://github.com/pytorch/tensordict/pull/4340)** — Proposed support for `unbiased=` in `torch.var` and `torch.std`. The maintainer [credited my proposal in their merged fix](https://github.com/pytorch/tensordict/pull/4345).
