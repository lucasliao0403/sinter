# Kernel tools: what each can do

Sources read 2026-11-28: the source of the packages in `targets/flux3_klein/runtime.json`, and scratch runs on an L40S
and a B200 on 2026-11-28. The image of every target with kernel tools in its `runtime.json` has all of them. None of
them downloads anything at run time.

Which GPUs each tool runs on: Triton, CUDA C++, NVRTC, Nsight Compute and `cuobjdump` run on every GPU of the harness.
The `sm_100` features below (`tcgen05`, tensor memory, 2-CTA MMA) and quack's GEMM run only on a Blackwell
data-center GPU such as the B200, and FlashAttention 4 only on `sm_90` and `sm_100`. The L40S is `sm_89`.

| Tool | Page | It can | It cannot |
| --- | --- | --- | --- |
| Triton 3.6 | the web: [triton-lang.org](https://triton-lang.org/main/index.html) | Tiled kernels in Python, compiled at the first call, with block-level control. | Choose `tcgen05` instructions, 2-CTA MMA or tensor memory by hand; set the memory access schedule of a kernel. |
| CUDA C++ (`torch.utils.cpp_extension`, `nvcc` 13.0) | `kernels/cuda.md` | Any kernel: launch configuration, shared memory, warp-level code, inline PTX for `sm_100a` (`tcgen05.*`, TMA, `cvt` to FP8 and FP4, cache hints). The kernel works on torch tensors with no copy. | Compile fast: about 20 to 30 s for a small module, most of it the torch headers. A tensor-core GEMM written from scratch in PTX is long. |
| NVRTC (`torch.cuda._compile_kernel`) | `kernels/cuda.md` | One `extern "C"` kernel from a string in under a second, with no C++ compiler. | Use the torch headers, return a tensor, or keep a cache on disk. It is a private function of torch. |
| CuTe DSL 4.8.1 (`cutlass.cute`) | `kernels/cute-dsl.md` | Kernels in Python with the CUTLASS abstractions: layouts, TMA (`cute.nvgpu.cpasync`), `tcgen05` MMA with tensor memory and 2-CTA MMA (`cute.nvgpu.tcgen05`), pipelines (`cutlass.pipeline`). Compiles in the Python process. | Keep `cute.compile` results on disk: each process compiles again (0.1 s for the elementwise example, longer for a GEMM). |
| quack 0.6.5 (CuTe DSL) | `kernels/cute-dsl.md` | A GEMM for `sm_100` with FP8 and bf16 inputs and fused epilogues (bias, activation, add, quantized output). FP8 at M=4224, N=18432, K=3072: 2.81 PFLOP/s, against 2.86 for `torch._scaled_mm`, with the same output bits. | Tune quickly: the first call of a shape took 67 s and left 17 MB in its cache. `tuned=False` uses one default configuration. |
| CUTLASS 4.8.1 C++ headers (`/opt/cutlass`) | `kernels/cuda.md` | CuTe C++ and the CUTLASS 3 collectives for `sm_100` (`cutlass/gemm/collective/collective_builder.hpp`, epilogue visitor trees) in a `load_inline` module: add `-I/opt/cutlass/include -I/opt/cutlass/tools/util/include` and `-std=c++17`. `/opt/cutlass/examples` holds the C++ and CuTe DSL examples of the release. | Compile fast: a CUTLASS GEMM template takes much longer than a plain kernel (not measured). |
| Nsight Compute 2026.4 (`ncu`) | `kernels/cuda.md` | The hardware counters of one kernel, as the unprivileged user: speed of light, memory and compute workload, stalls. On the B200 it needs `--clock-control none`. | Fix the clocks: the numbers are taken at the clocks the GPU runs at. |
| `cuobjdump`, `nvdisasm` 13.5 | `kernels/cuda.md` | The SASS of a cubin or a `.so`: `cuobjdump -sass <file>`. Triton keeps its own stages in the cache and on a compiled kernel (`kernel.asm["ttgir"]`, `["ptx"]`, `["cubin"]`). | |
| FlashAttention 4 (4.0.0b41) | `kernels/flash-attention-4.md` | Attention for `sm_90` and `sm_100`, called directly or as the flash backend of SDPA through an adapter. | Beat cuDNN at the shapes of this model: equal at 4176 tokens, 8% slower at 16464 tokens. |

## Compile caches

The harness stores the compile cache of an arm, the folders `~/.triton` and `~/.cache`, after a load, and puts it
back before the next load of the same code. It stores nothing when the two folders hold more than 32 MB in all, so
one large cache drops every other. In scratch runs the home folder `/scratch/home`, with every cache in it, lasts for the whole campaign.

| Tool | Cache folder | Measured size |
| --- | --- | --- |
| `torch.utils.cpp_extension` | `~/.cache/torch_extensions/py312_cu130/<name>/` | about 4 MB for one small module |
| CuTe DSL `cute.compile` | none | |
| quack | `~/.cache/quack` (`QUACK_CACHE_DIR`) | 17 MB after tuning one FP8 GEMM shape |
| FlashAttention 4 | `~/.cache/flash_attn_cute` (`FLASH_ATTENTION_CUTE_DSL_CACHE_DIR`) | 127 KB for one kernel |

## Rules of the image

- The packages of these tools were added next to the pinned ones without changing any version; the image build
  fails if one changes.
- `/usr/local/cuda` is the CUDA 13.0 toolkit of the pip wheels. `nvcc` compiles for `sm_100a`.
- A scratch run or an arm runs as an unprivileged user with its own home folder; every tool above compiles there.
