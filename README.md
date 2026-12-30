![Eljo Mustafaj — AI infrastructure, GPU kernels, compilers and AI agents](assets/header.svg)

I build compilers, write GPU kernels and run teams of AI agents on a single machine.

<p align="center">
  <a href="https://github.com/Eljo-M/latticeir"><img width="418" src="assets/latticeir.svg" alt="LatticeIR. More than 185 million FP32 output comparisons across repeated GPU calls, with zero mismatches."></a>
  <a href="https://github.com/Eljo-M/continuum"><img width="418" src="assets/continuum.svg" alt="CONTINUUM. Four-bit weight packing cut parameter storage for a 5.28 million parameter model from 21.12 MB to 3.10 MB."></a>
</p>

- **[LatticeIR](https://github.com/Eljo-M/latticeir/blob/main/project/PAIR.md)** — Fused two operations into one GPU launch while preserving FP32 rounding. Across eight shapes on an RTX 5060 Laptop GPU, separate calls took 1.21–1.94× as long, including validation and synchronization.
- **[CONTINUUM](https://github.com/Eljo-M/continuum/blob/main/project/SCALING.md)** — Packed weights for two classifiers, saving 85% of parameter storage. Accuracy fell by at most 0.22 percentage points across the held-out datasets. Dense FP32 CUDA Graphs still ran faster.
- **[KernelBench-RL](https://github.com/Eljo-M/kernelbench-rl)** — Adapted a 7B model with LoRA on an 8 GB GPU. [Explore two generated Triton kernels](https://eljo-m.github.io/kernelbench-rl/) and compare their outputs with the references.
- **[SwarmOS](https://github.com/Eljo-M/swarmos)** — Built a [Go scheduler and C++ execution kernel](https://github.com/Eljo-M/swarmos/blob/main/ARCHITECTURE.md) for local agents. The 44-event replay shows why a claim can remain disputed even when every task succeeds.
- **[AXIOM](https://github.com/Eljo-M/axiom)** — Traced a 16-bit arithmetic mismatch to one input pair and checked a wider sum against a C reference across 24 GPU programs.

### Open source

- **[Meta · Faiss](https://github.com/facebookresearch/faiss/pull/6204)** — Give each OpenMP worker its own buffer for parallel vector decoding.
- **[Google DeepMind · Optax](https://github.com/google-deepmind/optax/pull/1976)** — Preserve small differences between large integer costs in two assignment solvers.
- **[Microsoft · ONNX Runtime](https://github.com/microsoft/onnxruntime/pull/35017)** — Prevent CUDA quantization overflow and test packed 4-bit output.
- **[NVIDIA · CCCL](https://github.com/NVIDIA/cccl/pull/13589)** — Use the x86-64 `PDEP` instruction for `bit_expand` on CPUs with BMI2.
- **[Prometheus](https://github.com/prometheus/prometheus/pull/21060)** — Reuse a buffer to reduce allocations during label lookups.
- **[PyTorch · TensorDict](https://github.com/pytorch/tensordict/pull/4340)** — Proposed support for `unbiased=` in `torch.var` and `torch.std`. The maintainer [credited my proposal in their merged fix](https://github.com/pytorch/tensordict/pull/4345).
