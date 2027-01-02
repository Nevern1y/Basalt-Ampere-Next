// src/prefill/moe_mxfp4_i8.hpp - MMQ's products of MXFP4 experts on a kernel of their own, the same sums as its whole tiles.
#pragma once

#include "basalt/prefill/moe_mmq.hpp"

namespace basalt::prefill::mmq {

/// The kernel takes this product (whole tiles of rows and columns, up to 1,024 experts).
bool mxfp4_fits(const Product& p);
/// Readies the kernel on the current device (see load).
void mxfp4_load();
void mxfp4_run(const Product& p, void* stream);

}  // namespace basalt::prefill::mmq
