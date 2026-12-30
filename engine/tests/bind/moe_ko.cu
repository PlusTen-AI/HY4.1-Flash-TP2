// moe_ko.cu — tests only: kernels/moe/moe.cu built with its timing knockouts (HY41_MOE_KO: k_ws instantiations chosen
// by the HY41_MOE_KO environment variable at each call; 0 = the engine's kernels, the same code). test_moe.py --ko.
#define HY41_MOE_KO 1
#include "kernels/moe/moe.cu"
