// src/poly/situ_absent.cpp - Inkling 2's SiTU activation (situ_rows) lived in inkling2.cu, which this Qwen4-only
// port removed.  The experts' shared code still calls it behind `if (situ_beta_ > 0)`, and no family here ever sets
// situ_beta_, so the call is dead.  This file answers the declaration in include/strata/poly/kernels.hpp for the
// linker; it is never reached.
#include "strata/poly/kernels.hpp"

namespace strata::poly {
void situ_rows(const float*, float*, int, int, float, float, void*, void*, const ExpertScales*) {}
}  // namespace strata::poly
