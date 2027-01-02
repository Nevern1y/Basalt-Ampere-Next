# Mistral 5 Nano: 4-bit attention caches

`--kv k8v4` and `--kv nvfp4` are opt-in and round more than `fp8`, which holds the release's own bits. Every layer's attention rows
and the MTP block's take the format. The indexer's rows keep theirs, so its choice of keys is not rounded further.

| `--kv` | Keys | Values | Bytes a row |
| --- | --- | --- | ---: |
| `fp8` (default) | E4M3, an FP32 scale per 128 channels | the same | 528 |
| `k8v4` | E4M3, an FP32 scale per 128 channels | E2M1, an E4M3 scale per 16 channels | 416 |
| `nvfp4` | E2M1, an E4M3 scale per 16 channels | the same | 288 |

## Cost

Almost all of the loss comes from rounding the keys, which is why `k8v4` keeps them in FP8. The method is the
[quality suite](quality-suite.md); each row is paired with `fp8` on the same positions of the same 110 conversations (every fourth one
and the seven longest, 136,323 rows), with an IQ3_S pack on two cards below sm_89 in peer mode.

| Stored in 4 bits | Mean KLD, change from `fp8` | Top-1 agreement, change from `fp8` | PPL ratio to the reference |
| --- | ---: | ---: | ---: |
| nothing (`fp8`) | - | - | 1.0604 ± 0.0042 |
| values (`k8v4`) | +0.00061 ± 0.00011 | +0.014 ± 0.038 points | 1.0610 ± 0.0041 |
| keys | +0.00221 ± 0.00018 | -0.167 ± 0.039 points | 1.0626 ± 0.0043 |
| both (`nvfp4`) | +0.00253 ± 0.00020 | -0.151 ± 0.043 points | 1.0627 ± 0.0042 |

## How a 4-bit side is stored

- **Rotation:** a head's 256 channels are turned by the normalized 256-point Hadamard transform before they are rounded, so one large
  channel no longer sets the scale of the 15 beside it. The transform keeps dot products as they are: queries are turned the same way
  before they meet turned keys, and the sum over turned values is turned back. The keys of `k8v4` are stored unturned, as `fp8` stores
  them.
- **Scales:** each 16 channels try eight E4M3 scales, from one step below amax / 6 to six above, and keep the one with the least squared
  error, the smaller on a tie. amax / 6 is among them, so no group is further from its values than with that rule.
- **Range:** a 4-bit side has no FP32 scale. It holds magnitudes from 2^-10 to 2688 after the rotation; larger ones saturate and ones
  below half the smallest become zero.
- **Arithmetic:** a code times its scale has at most six significant bits, so it is exact in FP16, as are the E4M3 codes of `k8v4` keys.
  Queries are divided by their head's largest magnitude and rounded to FP16; the products are summed in FP32.
