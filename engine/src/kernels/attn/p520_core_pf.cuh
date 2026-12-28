// p520_core_pf.cuh — P2025 attn_pf3: the prefill attn_core (M ≥ 65; prefill rule 11-28: its own key tiling, not
// decode's), selected by patch::on(attn_pf3). Included by attn.cu inside its anonymous namespace (CoreP, LatPol).
// The kernel is the latent library's one-pass skeleton (kernels/latent/pf.cuh latent::k_pf) with this core's policy
// (attn.cu LatPol: natural exp, 576 dims as four quarters of 144, the sink).
//
// Arithmetic of a row (one fixed chain, whatever M and the other rows are): the row's keys in order — SWA the window
// max(0, pos − 511) … pos, DSA the list entries this rank owns (−1 and the other rank's skipped) — cut into tiles of 16;
// one online softmax over the tiles from m = −inf, l = 0, o = 0 (no 128-entry chunks, no fold), P rounded against the
// tile's own max (so every tile's max key enters the P·V MMA as exactly 1, as the base's chunk maxima do):
//   s = (Σ_q (Q·K)[dims 144q … 144q + 143]) · 1/16        four m16n8k16 chains of 9 k16 steps from +0, summed
//                                                          ((q0 + q1) + (q2 + q3)), fp32
//   mt = max_tile s;  mn = max(m, mt);  ref = mt, or mn when m − mt > 64
//   p = e^(s − ref);  lt = Σ p (lane sums ((p0 + p1) + (p2 + p3)) of 4 consecutive keys, then xor 1, xor 2)
//   l = l·e^(m − mn) + lt·e^(ref − mn);  m = mn
//   o = o·e^(ref' − ref) + bf16(p)·V   (ref' the previous tile's; o is kept against ref, ref' − ref ≤ 64: no overflow)
//                                       one k16 step (exact_p: + (p − bf16(p))·V)
//   end of the row: o = o·e^(ref − m)
// partial (m, l, o) as the base; final o·c with c = e^(ref − m)·(e^(m − M) / (l·e^(m − M) + e^(sink − M))) a head (one
// division a head instead of the base's (o·a) / den an element). vs fp64 (test_attn_pf) the error is at or below the base's.
// Scheduling (no effect on the bits): one CTA per (row, 32 heads) = two 16-head groups of 4 warps taking turns on the
// tensor cores (P2021's G0 QK, G1 QK, G0 P·V, G1 P·V), and a producer warp: the key rows by TMA bulk copies (1152 B
// each, L2 evict_last) into 4 tile buffers (full / empty mbarriers, ~48 rows in flight); DSA lists compacted at the
// start by all threads (loads in flight together). QK warp = (dims quarter, 16 keys) × the group's 16 heads (each K
// fragment serves two MMAs); P·V warp = 128 dims × the group's 16 heads; K / V fragments loaded two steps ahead; o is
// the only accumulator state (64 registers); the softmax 4 lanes a head (2 + 2 shuffles).
#pragma once

namespace p520 {

// P2037 lat_pf_pers: the same kernel as a persistent grid (kernels/latent pfp.cuh k_pfp) — k_pf's bits; P2047
// lat_pf_free: its two groups free-running (FR)
template <bool XP, bool FR>
inline void run_pfp(const CoreP& P, int items, cudaStream_t s) {
  constexpr int smem = int(sizeof(latent::pfp::Smem<LatPol, XP>)), kThr = latent::pfp::threads<LatPol>();
  static int nsm = 0;
  if (!nsm) {
    int dev;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&nsm, cudaDevAttrMultiProcessorCount, dev));
    CUDA_CHECK(cudaFuncSetAttribute(latent::k_pfp<LatPol, XP, FR>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem));
  }
  latent::k_pfp<LatPol, XP, FR><<<std::min(items, pf_sms(nsm, P.M)), kThr, smem, s>>>(P, items);  // (P4800)
}

// false: not taken (odd head sets, shared memory short): the next path runs
inline bool run(const CoreP& P, int rs, bool exact_p, cudaStream_t s) {
  if (P.nhs % 2) return false;
  constexpr int smem0 = int(sizeof(latent::pf::Smem<LatPol, false>)), smem1 = int(sizeof(latent::pf::Smem<LatPol, true>));
  constexpr int kThr = latent::pf::threads<LatPol>();
  static int ok = -1;
  if (ok < 0) {
    ok = smem1 <= smem_max();
    if (ok) {
      CUDA_CHECK(cudaFuncSetAttribute(latent::k_pf<LatPol, false>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem0));
      CUDA_CHECK(cudaFuncSetAttribute(latent::k_pf<LatPol, true>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem1));
    }
  }
  if (!ok) return false;
  if (patch::on(patch::attn_pf_rows) && p2043::run(P, exact_p, s)) return true;  // P2043 (SWA: three rows a CTA)
  if (patch::on(patch::lat_pf_pers) && (!P.list || P.ld % 4 == 0)) {  // P2037 (list rows in 16-byte pieces)
    const bool fr = patch::on(patch::lat_pf_free);  // P2047
    if (exact_p) fr ? run_pfp<true, true>(P, rs / 2, s) : run_pfp<true, false>(P, rs / 2, s);
    else fr ? run_pfp<false, true>(P, rs / 2, s) : run_pfp<false, false>(P, rs / 2, s);
    return true;
  }
  if (exact_p) latent::k_pf<LatPol, true><<<rs / 2, kThr, smem1, s>>>(P);
  else latent::k_pf<LatPol, false><<<rs / 2, kThr, smem0, s>>>(P);
  return true;
}

}  // namespace p520
