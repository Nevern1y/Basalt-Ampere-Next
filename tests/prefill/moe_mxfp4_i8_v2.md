# moe_mxfp4_i8_v2 — the int8 tensor-core MXFP4 products gate

`moe_mxfp4_i8_v2.cu` drives random products through the real `Product` interface of
`src/prefill/moe_mxfp4_i8_v2.cu`. Every correctness run compares three things: the v2
kernel against a CPU reference built from the same operands, the production kernel it
replaces (`mxfp4_run`, `src/prefill/moe_mxfp4_i8.cu`) against that same reference, and
v2 against the production kernel. Scales are powers of two and every 32-column dot is an
int32 sum, so all three agree bit for bit and the gate is exact equality: a non-finite
row, a moved bit, or a value that moved where the reference sits near zero fails the run
and returns nonzero. Exit 77 (ctest skip) without an sm_80 or newer GPU.

## Modes

```
moe_mxfp4_i8_v2_test M N K E seed [u [hexBn] | d | b [iters]]
moe_mxfp4_i8_v2_test r file.bin
```

`r` is a command form of its own, not another positional: the capture is read only when
the first argument is `r`. Written after the dimensions it is just an argument, and the
run stays a synthetic product.

| mode | what it checks |
|---|---|
| *(none)* | the registered ctest path: two products, the default `256 x 512 x 1024` and the narrowest tile the kernel's contract allows `256 x 512 x 256` (an expert row is `K/32*17` bytes and the stage windows assume that stride is 8-byte aligned, so `K` stays a multiple of 256). Each product prints three lines: `int8_v2` and `int8_prod` against the CPU reference, and `int8_parity` of v2 against the production kernel |
| `u [hexBn]` | uniform probe: `A=1, SA=1, SB=128`, every weight nibble `hexBn`; prints `C[0][0..7]`, expected `K * value` |
| `d` | dumps block (0,0,0) step-0 codes and scales and compares them against `Bn`/`SB`. Needs `M=N=128, E=1`. Backed by `mxfp4_v2_dbg()`, which writes the tile's `128 x 128` int8 codes and then the `4 x 128` FP32 scales row-major (row `r`'s four 32-column scales at `r * 4 + k`); both counts feed the exit status |
| `b [iters]` | timing: reports v2 and production microseconds, TOPS and speedup (default 50 iterations). No reference, no gate |
| `r file.bin` | replays a product captured from the live engine (`cap_*.bin`, any path), runs both paths and compares each against the reference decoded from the captured `xq`/`W`; expert ids are remapped to identity. `REPLAY_SYN=a|w|aw` replaces one side with benign synthetic data (a bisection knob): `w` gives every 17-byte weight block of the row the scale byte 128 and codes `0x11`, `a` gives the activations `A=1, SA=1` |

## Build

Through the engine's build (the `mmq` library and its flags do the work). A clean build
directory defaults to `sm_120` (`cmake/target_arch.cmake`), so name the card: `80` for an
A100 or A30, `86` for the RTX 30 series:

```sh
cmake -B build -DBUILD_TESTING=ON -DCMAKE_CUDA_ARCHITECTURES=80 \
  && cmake --build build --target moe_mxfp4_i8_v2_test
ctest --test-dir build -R moe_mxfp4_i8_v2_test --output-on-failure
```

Standalone, against the tree (needs CUDA 11 or newer; the kernel uses `cp.async` and
the int8 tensor cores, so `sm_80` or newer):

```sh
nvcc -O3 -arch=sm_80 -I include -I src/prefill \
    tests/prefill/moe_mxfp4_i8_v2.cu src/prefill/moe_mxfp4_i8_v2.cu src/prefill/moe_mxfp4_i8.cu \
    -o moe_mxfp4_i8_v2_test
```

## Run

The engine's own row-major expert shapes are gate/up `4608 x 5120` and down
`5120 x 2304`; the CPU reference is `O(M*N*K)`, so keep `M` small on the big shapes.

```sh
./moe_mxfp4_i8_v2_test                          # the registered path, expect PASS on both tiles
./moe_mxfp4_i8_v2_test 256 512 1024 2 7         # one random product, expect PASS
./moe_mxfp4_i8_v2_test 128 128 1024 1 7 d       # step-0 decode dump against Bn/SB
./moe_mxfp4_i8_v2_test 512 4608 5120 6 7 u 11   # uniform probe, expect C == K * 1
./moe_mxfp4_i8_v2_test 512 4608 5120 2 7 b 200  # timing
./moe_mxfp4_i8_v2_test r cap_13.bin             # replay a captured engine product
```

Expected: every correctness run ends with three lines,
`int8_v2 MxNxK E=e: max abs 0.000e+00  max rel 0.000e+00  exact <n>/<n>  PASS`, the same
`int8_prod` line for the production kernel, and
`int8_parity v2 vs prod MxNxK E=e: max abs 0.000e+00  exact <n>/<n>  PASS` (exit 0); the
`d` run prints `codes mismatches: 0 / 16384` and `scales mismatches: 0 / 512`; a replay
reports worst errors of `0.0000e+00` for v2 against the reference.

The `b` run prints `bench MxNxK E=e: v2 <us> (<tops> TOPS)  prod <us> (<tops> TOPS)
speedup <s>x`. That line is a measurement of the moment, not a gate: the ratio moves with
the power limit, the shape and the batch. On the hardware this PR was measured on — two
A100 80GB PCIe cards held to their 225 W limit — the gate/up shape `4608 x 5120` with
`E=6` measured 94.5 TOPS for v2 against 75.2 for the production kernel at `M=2048` (seed
7, 100 iterations) and 95.1 against 76.7 at `M=4096`, the down shape `5120 x 2304`
measured 85.7 against 67.8 at `M=2048`, and at `M=512` both kernels fall to 69.3 and
62.2. The PR's evidence section carries the ordered comparison; nothing here promises a
speedup.

The engine selects this path with `--int8-moe on` (default `off`); the test calls
`mxfp4_v2_run` directly, so it needs no flag.
