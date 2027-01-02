// src/prefill/moe_mxfp4_i8_v2.hpp - see moe_mxfp4_i8_v2.cu. Second-generation int8 tensor-core MXFP4 experts GEMM:
// three cp.async stages with the nibble decode overlapping the MMA, and the 2^23 magic for the int32 -> float
// conversion of every 32-column dot. Row-major MXFP4 products only; mxfp4_v2_fits() says whether a Product can go
// through it, mxfp4_v2_run() launches it. Same numerics as moe_mxfp4_i8.cu: int32 dots, FP32 rescale per 32 columns.
#pragma once

#include "basalt/prefill/moe_mmq.hpp"

namespace basalt::prefill::mmq {

bool mxfp4_v2_fits(const Product& p);
void mxfp4_v2_run(const Product& p, void* stream);
void mxfp4_v2_dbg(const Product& p, void* stream, uint8_t* dbg);   // test only: block (0,0,0) step-0 dump

}  // namespace basalt::prefill::mmq
