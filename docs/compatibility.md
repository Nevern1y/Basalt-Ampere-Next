# Compatibility and field reports

## Muse Glimmer ATX Compact on a desktop RTX 3080

[Community report #14 by @gabrielemantovani](https://github.com/Nevern1y/Basalt-Ampere-Next/issues/14) — **v0.3.0-beta.5**, not a measurement of 1.0.0. Windows 11, NVIDIA 621.47, CUDA 13.5, RTX 3080 10 GB PCIe 4.0 x16 at 320 W, Ryzen 7 5800X, 32 GB DDR4-3600. The desktop and other apps used about 1.4 GB of VRAM before loading. One client, context 65536, --spec 0, no vision or drafter, FP16 KV and activations, RAM reserve 4096 MiB. Server-side decode excludes prefill.

| VRAM reserve | Weights on GPU | Streamed from RAM | Core (tok/s) | Code (tok/s) |
| ---: | ---: | ---: | ---: | ---: |
| 1152 MiB | 5.70 GiB | 1.75 GiB | 29.69 | 28.99 |
| 512 MiB | 6.38 GiB | 1.07 GiB | 31.80 | 32.42 |

The baseline is the second of two runs (median TTFT 654/603 ms); the lower reserve was tested once. Reported variation was about 5%. A smaller reserve leaves less desktop headroom. The first configuration passed 8/10 small coding tasks, including 0/2 PowerShell tasks.
