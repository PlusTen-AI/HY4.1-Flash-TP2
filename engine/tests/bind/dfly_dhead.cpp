// Binding for tests/test_dfly_dhead.py: kernels/dhead (dhead.h) on torch tensors — the DFly2.1 drafting kernels, the
// INT4 linear wrappers and the load-time RTN conversion (host, cpu tensors). Built from kernels/dhead/dhead.cu with the
// producers its fused forms are checked against (kernels/ihc norm.cu, kernels/misc misc.cu, model/patches.cc).
#include <c10/cuda/CUDAGuard.h>
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <cmath>
#include <vector>

#include "kernels/attn/attn.h"
#include "kernels/dhead/dhead.h"
#include "kernels/ihc/ihc.h"
#include "kernels/linear/linear.h"
#include "kernels/misc/misc.h"
#include "kernels/sample/sample.h"

namespace {
using PLUS_NS::bf16;

cudaStream_t cur() { return c10::cuda::getCurrentCUDAStream().stream(); }
void cuda_c(const torch::Tensor& t, const char* n) {
  TORCH_CHECK(t.is_cuda() && t.is_contiguous(), n, ": cuda, contiguous");
}
template <typename T>
T* p(const torch::Tensor& t) {
  return reinterpret_cast<T*>(t.data_ptr());
}

torch::Tensor lists(torch::Tensor sel, int nsel, int layer, torch::Tensor slot, torch::Tensor anchor, int Q, int ld) {
  cuda_c(sel, "sel"), cuda_c(slot, "slot"), cuda_c(anchor, "anchor");
  const int B = int(slot.numel());
  auto out = torch::empty({B * Q, ld}, sel.options().dtype(torch::kInt32));
  PLUS_NS::dhead_lists(p<int>(sel), nsel, layer, p<int>(slot), p<int>(anchor), B, Q, p<int>(out), ld, cur());
  return out;
}

torch::Tensor scale(torch::Tensor x, torch::Tensor sc) {
  cuda_c(x, "x"), cuda_c(sc, "sc");
  auto y = torch::empty_like(x);
  PLUS_NS::dhead_scale(p<bf16>(x), size_t(x.numel()), p<bf16>(sc), p<bf16>(y), cur());
  return y;
}

torch::Tensor lcadd(torch::Tensor L, torch::Tensor D, int64_t ldo) {
  cuda_c(L, "L"), cuda_c(D, "D");
  const int B = int(L.size(0)), V = int(L.size(1));
  auto out = torch::full({B, ldo}, NAN, L.options().dtype(torch::kFloat32));
  PLUS_NS::dhead_lcadd(p<bf16>(L), p<bf16>(D), B, V, p<float>(out), long(ldo), cur());
  return out;
}

torch::Tensor conf(torch::Tensor H, torch::Tensor hrow, torch::Tensor low, torch::Tensor w, torch::Tensor b) {
  cuda_c(H, "H"), cuda_c(hrow, "hrow"), cuda_c(low, "low"), cuda_c(w, "w"), cuda_c(b, "b");
  const int R = int(hrow.numel());
  auto out = torch::empty({R}, H.options().dtype(torch::kFloat32));
  PLUS_NS::dhead_conf(p<bf16>(H), p<int>(hrow), p<bf16>(low), p<bf16>(w), p<bf16>(b), R, p<float>(out), cur());
  return out;
}

void qrows(torch::Tensor lg, torch::Tensor slot, int step, int nd, torch::Tensor qs) {
  cuda_c(lg, "lg"), cuda_c(slot, "slot"), cuda_c(qs, "qs");
  PLUS_NS::dhead_qrows(p<float>(lg), int(lg.size(0)), int(lg.size(1)), p<int>(slot), step, nd, p<float>(qs), cur());
}

std::vector<torch::Tensor> rtn_fp8(torch::Tensor w, torch::Tensor bs) {  // cpu: uint8 [n, k], int16 [⌈n/128⌉, k/128]
  TORCH_CHECK(!w.is_cuda() && w.is_contiguous() && bs.is_contiguous(), "rtn_fp8: cpu, contiguous");
  const int n = int(w.size(0)), k = int(w.size(1));
  auto codes = torch::empty({n, k / 2}, w.options().dtype(torch::kUInt8));
  auto sc = torch::empty({n, k / 128}, w.options().dtype(torch::kInt16));
  PLUS_NS::dhead_rtn_fp8(p<uint8_t>(w), p<uint16_t>(bs), n, k, p<uint8_t>(codes), p<uint16_t>(sc));
  return {codes, sc};
}

std::vector<torch::Tensor> rtn_bf16(torch::Tensor w) {  // cpu: int16 (bf16 bits) [n, k]
  TORCH_CHECK(!w.is_cuda() && w.is_contiguous(), "rtn_bf16: cpu, contiguous");
  const int n = int(w.size(0)), k = int(w.size(1));
  auto codes = torch::empty({n, k / 2}, w.options().dtype(torch::kUInt8));
  auto sc = torch::empty({n, k / 128}, w.options().dtype(torch::kInt16));
  PLUS_NS::dhead_rtn_bf16(p<uint16_t>(w), n, k, p<uint8_t>(codes), p<uint16_t>(sc));
  return {codes, sc};
}

// codes uint8 [n, k/2], scales int16 [n, k/128] (cuda), x bf16 [M, k] → y bf16 [M, n] (make, act, gemm, free)
torch::Tensor dlin(torch::Tensor codes, torch::Tensor sc, torch::Tensor x) {
  cuda_c(codes, "codes"), cuda_c(sc, "sc"), cuda_c(x, "x");
  const int n = int(codes.size(0)), k = int(codes.size(1)) * 2, M = int(x.size(0));
  auto s = cur();
  PLUS_NS::DLin L = PLUS_NS::dlin_make(p<uint8_t>(codes), p<uint16_t>(sc), n, k, s);
  auto q = torch::empty({M, k}, x.options().dtype(torch::kUInt8));
  auto qs = torch::empty({M}, x.options().dtype(torch::kFloat32));
  auto y = torch::empty({M, n}, x.options());
  PLUS_NS::dlin_act(p<bf16>(x), k, M, k, p<uint8_t>(q), k, p<float>(qs), s);
  PLUS_NS::dlin_gemm(L, p<uint8_t>(q), p<float>(qs), k, M, p<bf16>(y), n, s);
  C10_CUDA_CHECK(cudaStreamSynchronize(s));
  PLUS_NS::dlin_free(L);
  return y;
}
// x bf16 [M, k] (cuda) → (q uint8 [M, k], qs fp32 [M]): dlin_act (the official per-token rule)
std::vector<torch::Tensor> act(torch::Tensor x) {
  cuda_c(x, "x");
  const int M = int(x.size(0)), k = int(x.size(1));
  auto q = torch::empty({M, k}, x.options().dtype(torch::kUInt8));
  auto qs = torch::empty({M}, x.options().dtype(torch::kFloat32));
  PLUS_NS::dlin_act(p<bf16>(x), k, M, k, p<uint8_t>(q), k, p<float>(qs), cur());
  return {q, qs};
}

// P3210 timing: linear A (codes / scales as dlin, cuda) and optionally B (codes2 numel 0: none; same k) on the
// activation (q, qs) through dlin_gemm_at's schedule (S < 0: the decode kind, B a second call; else dec2 split S, depth
// D, NT token tiles a CTA — 0: the rule's), iters calls, each after a 96 MiB read (L2 flushed, clean) when flush →
// [y, y2 (empty without B), ms of a call (mean, events around the call only)]
std::vector<torch::Tensor> i4time(torch::Tensor codes, torch::Tensor sc, torch::Tensor codes2, torch::Tensor sc2,
                                  torch::Tensor q, torch::Tensor qs, int S, int D, int NT, int iters, bool flush) {
  cuda_c(codes, "codes"), cuda_c(sc, "sc"), cuda_c(q, "q"), cuda_c(qs, "qs");
  const bool two = codes2.numel() > 0;
  const int n = int(codes.size(0)), k = int(codes.size(1)) * 2, M = int(q.size(0));
  const int n2 = two ? int(codes2.size(0)) : 0;
  auto s = cur();
  PLUS_NS::DLin A = PLUS_NS::dlin_make(p<uint8_t>(codes), p<uint16_t>(sc), n, k, s), B;
  if (two) B = PLUS_NS::dlin_make(p<uint8_t>(codes2), p<uint16_t>(sc2), n2, k, s);
  auto y = torch::empty({M, n}, q.options().dtype(torch::kBFloat16));
  auto y2 = torch::empty({two ? M : 0, n2}, q.options().dtype(torch::kBFloat16));
  static torch::Tensor fl;  // 96 MiB read (a sum: L2 left clean — a write would leave it dirty for the call to evict)
  if (flush && !fl.defined()) fl = torch::ones({24 << 20}, q.options().dtype(torch::kFloat32));
  std::vector<cudaEvent_t> ev(2 * size_t(iters));
  for (auto& e : ev) C10_CUDA_CHECK(cudaEventCreate(&e));
  for (int i = 0; i < iters; i++) {
    if (flush) (void)fl.sum();
    C10_CUDA_CHECK(cudaEventRecord(ev[2 * i], s));
    PLUS_NS::dlin_gemm_at(A, two ? &B : nullptr, p<uint8_t>(q), p<float>(qs), k, M, p<bf16>(y), n,
                          two ? p<bf16>(y2) : nullptr, n2, S, D, NT, s);
    C10_CUDA_CHECK(cudaEventRecord(ev[2 * i + 1], s));
  }
  C10_CUDA_CHECK(cudaStreamSynchronize(s));
  double tot = 0;
  for (int i = 0; i < iters; i++) {
    float ms = 0;
    C10_CUDA_CHECK(cudaEventElapsedTime(&ms, ev[2 * i], ev[2 * i + 1]));
    tot += ms;
  }
  for (auto& e : ev) cudaEventDestroy(e);
  PLUS_NS::dlin_free(A);
  if (two) PLUS_NS::dlin_free(B);
  return {y, y2, torch::tensor({tot / iters})};
}
// ---- P3211 / P3212 checks: each fused producer (or the PDL act copy) beside the producer + dlin_act -----------------
// rmsnorm of a (+ b) by w (eps 1e-5): fused → rmsnorm_q8, else rmsnorm then dlin_act → [out, sum, q, qs]
std::vector<torch::Tensor> rms(torch::Tensor a, torch::Tensor b, torch::Tensor w, bool fused) {
  const int T = int(a.size(0)), n = int(a.size(1));
  auto out = torch::empty_like(a), sum = torch::empty_like(a);
  auto q = torch::empty({T, n}, a.options().dtype(torch::kUInt8));
  auto qs = torch::empty({T}, a.options().dtype(torch::kFloat32));
  const bf16* bp = b.numel() ? p<bf16>(b) : nullptr;
  if (fused) {
    PLUS_NS::rmsnorm_q8(p<bf16>(a), bp, p<bf16>(w), T, n, 1e-5f, p<bf16>(out), p<bf16>(sum), p<uint8_t>(q), n,
                        p<float>(qs), cur());
  } else {
    PLUS_NS::rmsnorm(p<bf16>(a), bp, p<bf16>(w), T, n, 1e-5f, p<bf16>(out), p<bf16>(sum), cur());
    PLUS_NS::dlin_act(p<bf16>(out), n, T, n, p<uint8_t>(q), n, p<float>(qs), cur());
  }
  return {out, sum, q, qs};
}
// silu(g) ⊙ u rows: fused → dhead_silu_q8, else silu_mul then dlin_act → [q, qs]
std::vector<torch::Tensor> silu(torch::Tensor g, torch::Tensor u, bool fused) {
  const int M = int(g.size(0)), n = int(g.size(1));
  auto q = torch::empty({M, n}, g.options().dtype(torch::kUInt8));
  auto qs = torch::empty({M}, g.options().dtype(torch::kFloat32));
  if (fused) {
    PLUS_NS::dhead_silu_q8(p<bf16>(g), p<bf16>(u), M, n, p<uint8_t>(q), n, p<float>(qs), cur());
  } else {
    auto o = torch::empty_like(g);
    PLUS_NS::silu_mul(p<bf16>(g), p<bf16>(u), size_t(M) * n, p<bf16>(o), cur());
    PLUS_NS::dlin_act(p<bf16>(o), n, M, n, p<uint8_t>(q), n, p<float>(qs), cur());
  }
  return {q, qs};
}
// bf16(x · sc[0]) rows: fused → dhead_scale_q8, else dhead_scale then dlin_act → [y, q, qs]
std::vector<torch::Tensor> scl(torch::Tensor x, torch::Tensor sc, bool fused) {
  const int B = int(x.size(0)), n = int(x.size(1));
  auto y = torch::empty_like(x);
  auto q = torch::empty({B, n}, x.options().dtype(torch::kUInt8));
  auto qs = torch::empty({B}, x.options().dtype(torch::kFloat32));
  if (fused) {
    PLUS_NS::dhead_scale_q8(p<bf16>(x), B, n, p<bf16>(sc), p<bf16>(y), p<uint8_t>(q), n, p<float>(qs), cur());
  } else {
    PLUS_NS::dhead_scale(p<bf16>(x), size_t(B) * n, p<bf16>(sc), p<bf16>(y), cur());
    PLUS_NS::dlin_act(p<bf16>(y), n, B, n, p<uint8_t>(q), n, p<float>(qs), cur());
  }
  return {y, q, qs};
}
// P3214: attn_prep of qkv rows [M, 1600] (c_q 1024 | kv 576; no cache, no krow; rows: position = index) — fused →
// attn_prep_q8, else attn_prep then dlin_act of its c_q → [cq_out, q, qs]
std::vector<torch::Tensor> prep(torch::Tensor qkv, torch::Tensor wq, torch::Tensor wkv, bool fused) {
  const int M = int(qkv.size(0)), ld = int(qkv.size(1));
  auto cqo = torch::empty({M, 1024}, qkv.options());
  auto q = torch::empty({M, 1024}, qkv.options().dtype(torch::kUInt8));
  auto qs = torch::empty({M}, qkv.options().dtype(torch::kFloat32));
  std::vector<PLUS_NS::AttnRow> hr(static_cast<size_t>(M));
  for (int r = 0; r < M; r++) hr[size_t(r)] = PLUS_NS::AttnRow{4000 + r, 0, 0, 4000, 4000 + M - 1};
  auto rows = torch::empty({M * int(sizeof(PLUS_NS::AttnRow))}, qkv.options().dtype(torch::kUInt8));
  C10_CUDA_CHECK(cudaMemcpyAsync(rows.data_ptr(), hr.data(), hr.size() * sizeof(PLUS_NS::AttnRow),
                                 cudaMemcpyHostToDevice, cur()));
  const auto* rp = reinterpret_cast<const PLUS_NS::AttnRow*>(rows.data_ptr());
  const PLUS_NS::AttnCache c{};
  const bf16* x = p<bf16>(qkv);
  if (fused) {
    PLUS_NS::attn_prep_q8(x, ld, p<bf16>(wq), p<bf16>(cqo), 1024, x + 1024, ld, p<bf16>(wkv), rp, M, 1e7f, c, nullptr,
                          p<uint8_t>(q), 1024, p<float>(qs), cur());
  } else {
    PLUS_NS::attn_prep(x, ld, p<bf16>(wq), p<bf16>(cqo), 1024, x + 1024, ld, p<bf16>(wkv), rp, M, 1e7f, c, nullptr,
                       cur());
    PLUS_NS::dlin_act(p<bf16>(cqo), 1024, M, 1024, p<uint8_t>(q), 1024, p<float>(qs), cur());
  }
  C10_CUDA_CHECK(cudaStreamSynchronize(cur()));
  return {cqo, q, qs};
}

// DEBUG 12-26 (B 4 determinism): dlin_gemm2x (two activations, one launch; pdl as given) vs the two dlin_gemm calls,
// reps times on the same inputs → [launches whose outputs differed from the separate calls' (out of reps)]
int g2x_rep(torch::Tensor ca, torch::Tensor sa, torch::Tensor cb, torch::Tensor sb, torch::Tensor xa, torch::Tensor xb,
            int reps, bool pdl) {
  auto s = cur();
  const int na = int(ca.size(0)), ka = int(ca.size(1)) * 2, nb = int(cb.size(0)), kb = int(cb.size(1)) * 2;
  const int M = int(xa.size(0));
  PLUS_NS::DLin A = PLUS_NS::dlin_make(p<uint8_t>(ca), p<uint16_t>(sa), na, ka, s);
  PLUS_NS::DLin B = PLUS_NS::dlin_make(p<uint8_t>(cb), p<uint16_t>(sb), nb, kb, s);
  auto oq = xa.options().dtype(torch::kUInt8), of = xa.options().dtype(torch::kFloat32);
  auto qa = torch::empty({M, ka}, oq), qb = torch::empty({M, kb}, oq), sca = torch::empty({M}, of),
       scb = torch::empty({M}, of);
  PLUS_NS::dlin_act(p<bf16>(xa), ka, M, ka, p<uint8_t>(qa), ka, p<float>(sca), s);
  PLUS_NS::dlin_act(p<bf16>(xb), kb, M, kb, p<uint8_t>(qb), kb, p<float>(scb), s);
  auto ya0 = torch::empty({M, na}, xa.options()), yb0 = torch::empty({M, nb}, xa.options());
  PLUS_NS::dlin_gemm(A, p<uint8_t>(qa), p<float>(sca), ka, M, p<bf16>(ya0), na, s, true, false);
  PLUS_NS::dlin_gemm(B, p<uint8_t>(qb), p<float>(scb), kb, M, p<bf16>(yb0), nb, s, true, false);
  int bad = 0;
  for (int i = 0; i < reps; i++) {
    auto ya = torch::full({M, na}, 7.f, xa.options()), yb = torch::full({M, nb}, 7.f, xa.options());
    PLUS_NS::dlin_gemm2x(A, p<uint8_t>(qa), p<float>(sca), ka, B, p<uint8_t>(qb), p<float>(scb), kb, M, p<bf16>(ya), na,
                         p<bf16>(yb), nb, s, true, pdl);
    bad += !(torch::equal(ya.view(torch::kInt16), ya0.view(torch::kInt16)) &&
             torch::equal(yb.view(torch::kInt16), yb0.view(torch::kInt16)));
  }
  PLUS_NS::dlin_free(A), PLUS_NS::dlin_free(B);
  return bad;
}

// ---- P3216 checks: each fused form beside the launches it replaces --------------------------------------------------
// [left ; right] rows: left = L rows lrow (normed by lw when lw non-empty), right = R rows rrow normed by rw; fused →
// rmsnorm_pair_q8, else gather_rows + rmsnorm (each half) + 2-D row copies + dlin_act → [q, qs]
std::vector<torch::Tensor> pair(torch::Tensor L, torch::Tensor lrow, torch::Tensor lw, torch::Tensor R,
                                torch::Tensor rrow, torch::Tensor rw, bool fused) {
  auto s = cur();
  const int T = int(rrow.numel()), n = int(R.size(1));
  auto q = torch::empty({T, 2 * n}, R.options().dtype(torch::kUInt8));
  auto qs = torch::empty({T}, R.options().dtype(torch::kFloat32));
  const bool ln = lw.numel() > 0;
  if (fused) {
    PLUS_NS::rmsnorm_pair_q8(p<bf16>(L), n, p<int>(lrow), ln ? p<bf16>(lw) : nullptr, p<bf16>(R), n, p<int>(rrow),
                             p<bf16>(rw), T, n, 1e-5f, p<uint8_t>(q), 2 * n, p<float>(qs), s);
  } else {
    auto gl = torch::empty({T, n}, R.options()), gr = torch::empty({T, n}, R.options());
    auto zl = torch::empty({T, n}, R.options()), zr = torch::empty({T, n}, R.options());
    auto z = torch::empty({T, 2 * n}, R.options());
    const long HB = long(n) * 2;
    PLUS_NS::gather_rows(p<bf16>(L), HB, p<int>(lrow), T, p<bf16>(gl), HB, int(HB), s);
    PLUS_NS::gather_rows(p<bf16>(R), HB, p<int>(rrow), T, p<bf16>(gr), HB, int(HB), s);
    if (ln) PLUS_NS::rmsnorm(p<bf16>(gl), nullptr, p<bf16>(lw), T, n, 1e-5f, p<bf16>(zl), nullptr, s);
    PLUS_NS::rmsnorm(p<bf16>(gr), nullptr, p<bf16>(rw), T, n, 1e-5f, p<bf16>(zr), nullptr, s);
    C10_CUDA_CHECK(cudaMemcpy2DAsync(z.data_ptr(), 2 * HB, ln ? zl.data_ptr() : gl.data_ptr(), HB, HB, T,
                                     cudaMemcpyDeviceToDevice, s));
    C10_CUDA_CHECK(cudaMemcpy2DAsync(static_cast<uint8_t*>(z.data_ptr()) + HB, 2 * HB, zr.data_ptr(), HB, HB, T,
                                     cudaMemcpyDeviceToDevice, s));
    PLUS_NS::dlin_act(p<bf16>(z), 2 * n, T, 2 * n, p<uint8_t>(q), 2 * n, p<float>(qs), s);
  }
  return {q, qs};
}
// y = rmsnorm(a, w1), then rmsnorm_q8(y, b, w2): fused → rmsnorm2_q8, else the two launches → [out, sum, q, qs]
std::vector<torch::Tensor> norm2(torch::Tensor a, torch::Tensor w1, torch::Tensor b, torch::Tensor w2, bool fused) {
  auto s = cur();
  const int T = int(a.size(0)), n = int(a.size(1));
  auto out = torch::empty_like(a), sum = torch::empty_like(a), y = torch::empty_like(a);
  auto q = torch::empty({T, n}, a.options().dtype(torch::kUInt8));
  auto qs = torch::empty({T}, a.options().dtype(torch::kFloat32));
  if (fused) {
    PLUS_NS::rmsnorm2_q8(p<bf16>(a), p<bf16>(w1), nullptr, p<bf16>(b), p<bf16>(w2), T, n, 1e-5f, p<bf16>(out),
                         p<bf16>(sum), p<uint8_t>(q), n, p<float>(qs), s);
  } else {
    PLUS_NS::rmsnorm(p<bf16>(a), nullptr, p<bf16>(w1), T, n, 1e-5f, p<bf16>(y), nullptr, s);
    PLUS_NS::rmsnorm_q8(p<bf16>(y), p<bf16>(b), p<bf16>(w2), T, n, 1e-5f, p<bf16>(out), p<bf16>(sum), p<uint8_t>(q), n,
                        p<float>(qs), s);
  }
  return {out, sum, q, qs};
}
// every layer's key lists: fused → dhead_lists_all, else dhead_lists a layer → int32 [nl · B·Q, ld]
torch::Tensor lists_all(torch::Tensor sel, int nsel, int nl, torch::Tensor slot, torch::Tensor anchor, int Q, int ld,
                        bool fused) {
  const int B = int(slot.numel());
  auto out = torch::full({nl * B * Q, ld}, 7, sel.options().dtype(torch::kInt32));
  if (fused) {
    PLUS_NS::dhead_lists_all(p<int>(sel), nsel, nl, p<int>(slot), p<int>(anchor), B, Q, p<int>(out), ld, cur());
  } else {
    for (int l = 0; l < nl; l++)
      PLUS_NS::dhead_lists(p<int>(sel), nsel, l, p<int>(slot), p<int>(anchor), B, Q,
                           p<int>(out) + size_t(l) * B * Q * ld, ld, cur());
  }
  return out;
}
// x [M · Q, n] blocks of Q rows, rows 0 / 1 / 2 += gate_j ⊙ f: fused → dhead_gate_add3, else gate_add × 3 → x
torch::Tensor gate3(torch::Tensor x, int Q, torch::Tensor g0, torch::Tensor g1, torch::Tensor g2, torch::Tensor f,
                    bool fused) {
  auto y = x.clone();
  const int n = int(x.size(1)), M = int(f.size(0));
  if (fused) {
    PLUS_NS::dhead_gate_add3(p<bf16>(y), long(Q) * n, p<bf16>(g0), p<bf16>(g1), p<bf16>(g2), p<bf16>(f), n, M, n,
                             cur());
  } else {
    PLUS_NS::gate_add(p<bf16>(y), long(Q) * n, p<bf16>(g0), p<bf16>(f), n, M, n, cur());
    PLUS_NS::gate_add(p<bf16>(y) + n, long(Q) * n, p<bf16>(g1), p<bf16>(f), n, M, n, cur());
    PLUS_NS::gate_add(p<bf16>(y) + 2 * n, long(Q) * n, p<bf16>(g2), p<bf16>(f), n, M, n, cur());
  }
  return y;
}

// dlin_act (pdl: the PDL copy) → [q, qs]
std::vector<torch::Tensor> actp(torch::Tensor x, bool pdl) {
  const int M = int(x.size(0)), k = int(x.size(1));
  auto q = torch::empty({M, k}, x.options().dtype(torch::kUInt8));
  auto qs = torch::empty({M}, x.options().dtype(torch::kFloat32));
  PLUS_NS::dlin_act(p<bf16>(x), k, M, k, p<uint8_t>(q), k, p<float>(qs), cur(), pdl);
  return {q, qs};
}

// P3210–P3212 chain: one drafter layer's INT4 linears as dfly.cc runs them — [act → q_b] [input norm (+ act) → gate]
// [act → o] [post norm of o's output + xb (+ act) → MLP gate + up] [SiLU (+ act) → down] — on M rows; codes / scales:
// q_b, gate, o, mlp gate, mlp up, down (dlin layout); xq bf16 [M, 1024], xo [M, 4096], xa / xb [M, 3072], norm weights
// win / wpost [3072]. mode: 1 dec2 (P3210), 2 the producers quantize (P3211), 4 PDL (P3212, with 1), 8 q_b + gate one
// launch (P3215, with 1 and 2). iters chains, each after a 96 MiB read flush when flush; graph: the chain captured once
// and replayed → [q_b, gate, o, mlp gate, mlp up, down outputs (the last chain's), ms of a chain (mean, events around
// it)]
std::vector<torch::Tensor> chain(std::vector<torch::Tensor> codes, std::vector<torch::Tensor> scs, torch::Tensor xq,
                                 torch::Tensor xo, torch::Tensor xa, torch::Tensor xb, torch::Tensor win,
                                 torch::Tensor wpost, int mode, int iters, bool flush, bool graph) {
  TORCH_CHECK(codes.size() == 6 && scs.size() == 6, "chain: 6 linears");
  auto ps = c10::cuda::getStreamFromPool();  // (a capturable stream — never the legacy default one — current here)
  c10::cuda::CUDAStreamGuard guard(ps);
  auto s = cur();
  std::vector<PLUS_NS::DLin> L(6);
  for (int i = 0; i < 6; i++)
    L[size_t(i)] = PLUS_NS::dlin_make(p<uint8_t>(codes[size_t(i)]), p<uint16_t>(scs[size_t(i)]),
                                      int(codes[size_t(i)].size(0)), int(codes[size_t(i)].size(1)) * 2, s);
  const int M = int(xq.size(0)), H = 3072;
  const bool d2 = mode & 1, fu = mode & 2, pd = (mode & 4) && d2, qg = (mode & 8) && d2 && fu;
  auto ob = xq.options();
  auto oq = ob.dtype(torch::kUInt8), of = ob.dtype(torch::kFloat32);
  auto q8 = torch::empty({M, 2 * H}, oq), q8g = torch::empty({M, H}, oq), qs = torch::empty({M}, of),
       qsg = torch::empty({M}, of);
  auto yq = torch::empty({M, L[0].n}, ob), yg = torch::empty({M, L[1].n}, ob), yo = torch::empty({M, L[2].n}, ob);
  auto mg = torch::empty({M, L[3].n}, ob), mu = torch::empty({M, L[4].n}, ob), yd = torch::empty({M, L[5].n}, ob);
  auto A = torch::empty({M, H}, ob), X2 = torch::empty({M, H}, ob), ma = torch::empty({M, L[3].n}, ob);
  static torch::Tensor fl;
  if (flush && !fl.defined()) fl = torch::ones({24 << 20}, of);
  auto i4 = [&](const PLUS_NS::DLin& l, const bf16* x, int ldx, bf16* y) {
    PLUS_NS::dlin_act(x, ldx, M, l.k, p<uint8_t>(q8), l.k, p<float>(qs), s, pd);
    PLUS_NS::dlin_gemm(l, p<uint8_t>(q8), p<float>(qs), l.k, M, y, l.n, s, d2, pd);
  };
  auto one = [&]() {
    if (qg) {  // P3215: the input norm first (as the previous layer's end), then q_b + gate in one launch
      PLUS_NS::rmsnorm_q8(p<bf16>(xa), nullptr, p<bf16>(win), M, H, 1e-5f, p<bf16>(A), nullptr, p<uint8_t>(q8g), H,
                          p<float>(qsg), s);
      PLUS_NS::dlin_act(p<bf16>(xq), 1024, M, 1024, p<uint8_t>(q8), 1024, p<float>(qs), s, pd);
      PLUS_NS::dlin_gemm2x(L[0], p<uint8_t>(q8), p<float>(qs), 1024, L[1], p<uint8_t>(q8g), p<float>(qsg), H, M,
                           p<bf16>(yq), L[0].n, p<bf16>(yg), L[1].n, s, d2, pd);
    } else {
      i4(L[0], p<bf16>(xq), 1024, p<bf16>(yq));
    }
    if (!qg && fu) {
      PLUS_NS::rmsnorm_q8(p<bf16>(xa), nullptr, p<bf16>(win), M, H, 1e-5f, p<bf16>(A), nullptr, p<uint8_t>(q8g), H,
                          p<float>(qsg), s);
      PLUS_NS::dlin_gemm(L[1], p<uint8_t>(q8g), p<float>(qsg), H, M, p<bf16>(yg), L[1].n, s, d2, pd);
    } else if (!qg) {
      PLUS_NS::rmsnorm(p<bf16>(xa), nullptr, p<bf16>(win), M, H, 1e-5f, p<bf16>(A), nullptr, s);
      i4(L[1], p<bf16>(A), H, p<bf16>(yg));
    }
    i4(L[2], p<bf16>(xo), 4096, p<bf16>(yo));
    if (fu) {
      PLUS_NS::rmsnorm_q8(p<bf16>(yo), p<bf16>(xb), p<bf16>(wpost), M, H, 1e-5f, p<bf16>(A), p<bf16>(X2),
                          p<uint8_t>(q8), H, p<float>(qs), s);
    } else {
      PLUS_NS::rmsnorm(p<bf16>(yo), p<bf16>(xb), p<bf16>(wpost), M, H, 1e-5f, p<bf16>(A), p<bf16>(X2), s);
      PLUS_NS::dlin_act(p<bf16>(A), H, M, H, p<uint8_t>(q8), H, p<float>(qs), s, pd);
    }
    PLUS_NS::dlin_gemm2(L[3], L[4], p<uint8_t>(q8), p<float>(qs), H, M, p<bf16>(mg), L[3].n, p<bf16>(mu), L[4].n, s,
                        d2, pd);
    const int I = L[3].n;
    if (fu) {
      PLUS_NS::dhead_silu_q8(p<bf16>(mg), p<bf16>(mu), M, I, p<uint8_t>(q8), I, p<float>(qs), s);
      PLUS_NS::dlin_gemm(L[5], p<uint8_t>(q8), p<float>(qs), I, M, p<bf16>(yd), L[5].n, s, d2, pd);
    } else {
      PLUS_NS::silu_mul(p<bf16>(mg), p<bf16>(mu), size_t(M) * I, p<bf16>(ma), s);
      i4(L[5], p<bf16>(ma), I, p<bf16>(yd));
    }
  };
  cudaGraphExec_t gx = nullptr;
  if (graph) {  // the chain captured once (after an eager run), replayed below — as the drafting graph (P751) runs it
    one();
    cudaGraph_t gr = nullptr;
    C10_CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    one();
    C10_CUDA_CHECK(cudaStreamEndCapture(s, &gr));
    C10_CUDA_CHECK(cudaGraphInstantiate(&gx, gr, 0));
    C10_CUDA_CHECK(cudaGraphDestroy(gr));
  }
  std::vector<cudaEvent_t> ev(2 * size_t(iters));
  for (auto& e : ev) C10_CUDA_CHECK(cudaEventCreate(&e));
  for (int i = 0; i < iters; i++) {
    if (flush) (void)fl.sum();
    C10_CUDA_CHECK(cudaEventRecord(ev[2 * i], s));
    if (gx) C10_CUDA_CHECK(cudaGraphLaunch(gx, s));
    else one();
    C10_CUDA_CHECK(cudaEventRecord(ev[2 * i + 1], s));
  }
  C10_CUDA_CHECK(cudaStreamSynchronize(s));
  double tot = 0;
  for (int i = 0; i < iters; i++) {
    float ms = 0;
    C10_CUDA_CHECK(cudaEventElapsedTime(&ms, ev[2 * i], ev[2 * i + 1]));
    tot += ms;
  }
  for (auto& e : ev) cudaEventDestroy(e);
  if (gx) cudaGraphExecDestroy(gx);
  for (auto& l : L) PLUS_NS::dlin_free(l);
  C10_CUDA_CHECK(cudaStreamSynchronize(s));
  return {yq, yg, yo, mg, mu, yd, torch::tensor({tot / iters})};
}
// ---- P3217 / P3218 checks -------------------------------------------------------------------------------------------
// One correction step's tail on B rows: codes / scales of the whole out_proj [V, 128] (dlin layout, cuda), lowp bf16
// [B, 128] (the all-reduced down output), scale bf16 [1], L bf16 [B, V] (both ranks' head logits), slot int32 [B]; qs
// fp32 [nslots·nd, V] in/out (drawn: the q rows). mode 0: the base launches as the two ranks run them — dhead_scale_q8,
// dlin_gemm (dec2) on each half (dlin_rows), dhead_lcadd into that half of out (the all-gather's result), then
// dhead_qrows — the reference; 1: one rank's base launches (half 0, then dhead_qrows of the full rows; timing only);
// 2: dhead_lco; 3: dhead_lco as a PDL launch. iters calls (each after a 96 MiB read when flush) → [out fp32 [B, V],
// low bf16 [B, 128], ms a call (mean, events around the calls only)]
std::vector<torch::Tensor> lco(torch::Tensor codes, torch::Tensor sc, torch::Tensor lowp, torch::Tensor scale,
                               torch::Tensor L, torch::Tensor slot, int step, int nd, torch::Tensor qs, int mode,
                               bool drawn, int iters, bool flush) {
  cuda_c(codes, "codes"), cuda_c(sc, "sc"), cuda_c(lowp, "lowp"), cuda_c(L, "L"), cuda_c(slot, "slot");
  cuda_c(qs, "qs");
  auto s = cur();
  const int V = int(codes.size(0)), B = int(lowp.size(0)), H = V / 2;
  PLUS_NS::DLin F = PLUS_NS::dlin_make(p<uint8_t>(codes), p<uint16_t>(sc), V, 128, s);
  PLUS_NS::DLin hv[2] = {PLUS_NS::dlin_rows(F, 0, H), PLUS_NS::dlin_rows(F, H, H)};
  auto out = torch::full({B, V}, NAN, L.options().dtype(torch::kFloat32));
  auto low = torch::empty({B, 128}, L.options());
  auto q = torch::empty({B, 128}, L.options().dtype(torch::kUInt8));
  auto q8s = torch::empty({B}, L.options().dtype(torch::kFloat32));
  auto D = torch::empty({B, H}, L.options());
  std::vector<torch::Tensor> Lh;
  for (int h = 0; h < 2; h++) Lh.push_back(L.narrow(1, h * H, H).contiguous());
  static torch::Tensor fl;
  if (flush && !fl.defined()) fl = torch::ones({24 << 20}, L.options().dtype(torch::kFloat32));
  auto one = [&]() {
    if (mode >= 2) {
      PLUS_NS::dhead_lco(p<bf16>(lowp), B, p<bf16>(scale), p<bf16>(low), F, p<bf16>(L), V, p<float>(out), V,
                         p<int>(slot), step, nd, drawn ? p<float>(qs) : nullptr, s, mode == 3);
      return;
    }
    PLUS_NS::dhead_scale_q8(p<bf16>(lowp), B, 128, p<bf16>(scale), p<bf16>(low), p<uint8_t>(q), 128, p<float>(q8s), s);
    for (int h = 0; h < (mode == 0 ? 2 : 1); h++) {
      PLUS_NS::dlin_gemm(hv[h], p<uint8_t>(q), p<float>(q8s), 128, B, p<bf16>(D), H, s, true, false);
      PLUS_NS::dhead_lcadd(p<bf16>(Lh[size_t(h)]), p<bf16>(D), B, H, p<float>(out) + size_t(h) * H, V, s);
    }
    if (drawn) PLUS_NS::dhead_qrows(p<float>(out), B, V, p<int>(slot), step, nd, p<float>(qs), s);
  };
  std::vector<cudaEvent_t> ev(2 * size_t(iters));
  for (auto& e : ev) C10_CUDA_CHECK(cudaEventCreate(&e));
  for (int i = 0; i < iters; i++) {
    if (flush) (void)fl.sum();
    C10_CUDA_CHECK(cudaEventRecord(ev[2 * i], s));
    one();
    C10_CUDA_CHECK(cudaEventRecord(ev[2 * i + 1], s));
  }
  C10_CUDA_CHECK(cudaStreamSynchronize(s));
  double tot = 0;
  for (int i = 0; i < iters; i++) {
    float ms = 0;
    C10_CUDA_CHECK(cudaEventElapsedTime(&ms, ev[2 * i], ev[2 * i + 1]));
    tot += ms;
  }
  for (auto& e : ev) cudaEventDestroy(e);
  PLUS_NS::dlin_free(F);
  return {out, low, torch::tensor({tot / iters})};
}
// P3218 head front: a [M, 3072] (the last MLP's all-reduced output), b [M, 3072] (the residual), w1 (final_norm), hrow
// int32 [M] (a permutation), w2 (the LC hidden norm): fused → rmsnorm_head_q8, else rmsnorm(a, b, w1 → H), gather_rows
// (H by hrow), rmsnorm(·, w2 → zh), dlin_act → [H, zh, q, qs]
std::vector<torch::Tensor> headq(torch::Tensor a, torch::Tensor b, torch::Tensor w1, torch::Tensor hrow,
                                 torch::Tensor w2, bool fused) {
  auto s = cur();
  const int M = int(a.size(0)), n = int(a.size(1));
  auto H = torch::empty_like(a), zh = torch::empty_like(a), Hs = torch::empty_like(a);
  auto q = torch::empty({M, n}, a.options().dtype(torch::kUInt8));
  auto qs = torch::empty({M}, a.options().dtype(torch::kFloat32));
  if (fused) {
    PLUS_NS::rmsnorm_head_q8(p<bf16>(a), p<bf16>(b), p<bf16>(w1), p<int>(hrow), p<bf16>(w2), M, n, 1e-5f, p<bf16>(H),
                             p<bf16>(zh), p<uint8_t>(q), n, p<float>(qs), s);
  } else {
    const long HB = long(n) * 2;
    PLUS_NS::rmsnorm(p<bf16>(a), p<bf16>(b), p<bf16>(w1), M, n, 1e-5f, p<bf16>(H), nullptr, s);
    PLUS_NS::gather_rows(p<bf16>(H), HB, p<int>(hrow), M, p<bf16>(Hs), HB, int(HB), s);
    PLUS_NS::rmsnorm(p<bf16>(Hs), nullptr, p<bf16>(w2), M, n, 1e-5f, p<bf16>(zh), nullptr, s);
    PLUS_NS::dlin_act(p<bf16>(Hs), n, M, n, p<uint8_t>(q), n, p<float>(qs), s, true);
  }
  return {H, zh, q, qs};
}
// ---- the correction loop (dfly.cc's P3217 path, one GPU: no all-reduce — lowp is the down's own output — and no
// logit gather — Lf holds both halves already) ------------------------------------------------------------------------
// w: [lcg codes, lcg scales, lcu codes, lcu scales, lcd codes, lcd scales, lco codes (whole), lco scales] (dlin
// layouts, this rank's slices); zh bf16 [7·B, 3072] (RMS_hidden(H) step-major), emb bf16 [V, 3072], lce [3072], Lf bf16
// [7·B, V], sscale bf16 [7], bonus int32 [B], slot int32 [B], temp fp32 [B] (0: greedy), seed u64 [B] (int64), ctr u64
// [7·B]; qs fp32 [slots·7, V] (drawn: the q rows). skip: bit i leaves out launch i of a step (timing only: 1 the input
// norm pair, 2 gate + up, 4 SiLU, 8 down, 16 dhead_lco, 32 sample_rows). iters loops (each after a 96 MiB read when
// flush), graph: the loop captured once and replayed; ev: per-launch events (eager only, no PDL across them) →
// [drafts int32 [7·B], dlg fp32 [7·B, V], low bf16 [7·B, 128], ms a loop, ms of each launch kind (6, ev only)].
// form: bit 0 P3240 (dhead_silu_down for the SiLU + down: its time under "silu_q8", skip bit 4), bit 1 P3241
// (dhead_pair_gu for the input norm pair + gate / up: under "gate+up", skip bit 2), bit 2 P3242 (L2 policies in
// dhead_lco and — with bit 1 — dhead_pair_gu, the lines back to normal after the loop)
std::vector<torch::Tensor> lcloop(std::vector<torch::Tensor> w, torch::Tensor zh, torch::Tensor emb, torch::Tensor lce,
                                  torch::Tensor Lf, torch::Tensor sscale, torch::Tensor bonus, torch::Tensor slot,
                                  torch::Tensor temp, torch::Tensor seed, torch::Tensor ctr, torch::Tensor qs, int skip,
                                  int iters, bool flush, bool graph, bool ev, int form) {
  TORCH_CHECK(w.size() == 8, "lcloop: 8 weight tensors");
  auto ps = c10::cuda::getStreamFromPool();
  c10::cuda::CUDAStreamGuard guard(ps);
  auto s = cur();
  using PLUS_NS::DLin;
  auto mk = [&](int i) {
    return PLUS_NS::dlin_make(p<uint8_t>(w[size_t(i)]), p<uint16_t>(w[size_t(i) + 1]), int(w[size_t(i)].size(0)),
                              int(w[size_t(i)].size(1)) * 2, s);
  };
  DLin lcg = mk(0), lcu = mk(2), lcd = mk(4), lco = mk(6);
  const int B = int(bonus.numel()), Q = 7, R = Q * B, V = lco.n, H = 3072, I = lcg.n;
  const bool drawn = temp.gt(0).any().item<bool>();
  auto ob = zh.options();
  auto oq = ob.dtype(torch::kUInt8), of = ob.dtype(torch::kFloat32), oi = ob.dtype(torch::kInt32);
  auto q8 = torch::empty({B, 2 * H}, oq), qsc = torch::empty({B}, of);
  auto lg_g = torch::empty({B, I}, ob), lg_u = torch::empty({B, I}, ob), lowp = torch::empty({B, 128}, ob);
  auto low = torch::zeros({R, 128}, ob), dlg = torch::zeros({R, V}, of), drafts = torch::zeros({R}, oi);
  auto prob = torch::empty({B}, of), z0 = torch::zeros({B}, oi), topp = torch::ones({B}, of), minp = torch::zeros({B}, of);
  auto zt = torch::zeros({B}, of), z64 = torch::zeros({B}, ob.dtype(torch::kInt64));
  static torch::Tensor fl;
  if (flush && !fl.defined()) fl = torch::ones({24 << 20}, of);
  const auto* sd = reinterpret_cast<const uint64_t*>(seed.data_ptr());
  const auto* ct = reinterpret_cast<const uint64_t*>(ctr.data_ptr());
  std::vector<cudaEvent_t> ke;
  const bool kev = ev && !graph;
  int kn = 0;
  auto mark = [&]() {
    if (!kev) return;
    if (size_t(kn) >= ke.size()) {
      ke.emplace_back();
      C10_CUDA_CHECK(cudaEventCreate(&ke.back()));
    }
    C10_CUDA_CHECK(cudaEventRecord(ke[size_t(kn++)], s));
  };
  std::vector<double> kms(6, 0.0);
  auto loop = [&]() {
    kn = 0;
    mark();
    for (int st = 0; st < Q; st++) {
      const int* prev = st ? p<int>(drafts) + size_t(st - 1) * B : p<int>(bonus);
      if ((form & 8) && st) {  // P3247: the front ran in the previous step's persistent launch
      } else if (form & 2) {  // P3241 dfly_lcfront: the input rows inside the gate + up launch (its time under "gate+up")
        mark();
        if (!(skip & 2))
          PLUS_NS::dhead_pair_gu(p<bf16>(zh) + size_t(st) * B * H, H, p<bf16>(emb), H, prev, p<bf16>(lce), B, 1e-5f,
                                 lcg, lcu, p<bf16>(lg_g), I, p<bf16>(lg_u), I, s, true, (form & 4) != 0);
        mark();
      } else {
        if (!(skip & 1))
          PLUS_NS::rmsnorm_pair_q8(p<bf16>(zh) + size_t(st) * B * H, H, nullptr, nullptr, p<bf16>(emb), H, prev,
                                   p<bf16>(lce), B, H, 1e-5f, p<uint8_t>(q8), 2 * H, p<float>(qsc), s);
        mark();
        if (!(skip & 2))
          PLUS_NS::dlin_gemm2(lcg, lcu, p<uint8_t>(q8), p<float>(qsc), 2 * H, B, p<bf16>(lg_g), I, p<bf16>(lg_u), I, s,
                              true, true);
        mark();
      }
      if (form & 1) {  // P3240 dfly_lcmid: SiLU + quantization + down, one launch
        if (!(skip & 4)) PLUS_NS::dhead_silu_down(p<bf16>(lg_g), p<bf16>(lg_u), B, lcd, p<bf16>(lowp), 128, s, true);
        mark();
        mark();
      } else {
        if (!(skip & 4)) PLUS_NS::dhead_silu_q8(p<bf16>(lg_g), p<bf16>(lg_u), B, I, p<uint8_t>(q8), I, p<float>(qsc), s);
        mark();
        if (!(skip & 8)) PLUS_NS::dlin_gemm(lcd, p<uint8_t>(q8), p<float>(qsc), I, B, p<bf16>(lowp), 128, s, true, true);
        mark();
      }
      float* lg = p<float>(dlg) + size_t(st) * B * V;
      if (form & 8) {  // P3247: tail + draw + the next step's front, one persistent launch
        const bool nx = st + 1 < Q;
        PLUS_NS::dhead_lcpk(p<bf16>(lowp), B, p<bf16>(sscale) + st, p<bf16>(low) + size_t(st) * B * 128, lco,
                            p<bf16>(Lf) + size_t(st) * B * V, V, lg, V, p<int>(slot), st, Q,
                            drawn ? p<float>(qs) : nullptr, drawn ? p<float>(temp) : p<float>(zt),
                            drawn ? sd : reinterpret_cast<const uint64_t*>(z64.data_ptr()),
                            drawn ? ct + size_t(st) * B : reinterpret_cast<const uint64_t*>(z64.data_ptr()),
                            p<int>(drafts) + size_t(st) * B, drawn, nx ? &lcg : nullptr, nx ? &lcu : nullptr,
                            nx ? &lcd : nullptr, p<bf16>(zh) + size_t(nx ? st + 1 : st) * B * H, p<bf16>(emb),
                            p<bf16>(lce), 1e-5f, p<bf16>(lg_g), p<bf16>(lg_u), s);
        mark();
        mark();
        continue;
      }
      if (!(skip & 16))
        PLUS_NS::dhead_lco(p<bf16>(lowp), B, p<bf16>(sscale) + st, p<bf16>(low) + size_t(st) * B * 128, lco,
                           p<bf16>(Lf) + size_t(st) * B * V, V, lg, V, p<int>(slot), st, Q,
                           drawn ? p<float>(qs) : nullptr, s, true, (form & 4) != 0);
      mark();
      int* out = p<int>(drafts) + size_t(st) * B;
      if (!(skip & 32)) {
        if (drawn)
          PLUS_NS::sample_rows(lg, B, V, p<float>(temp), p<int>(z0), p<float>(topp), p<float>(minp), sd, ct + size_t(st) * B,
                               out, p<float>(prob), s);
        else
          PLUS_NS::sample_rows(lg, B, V, p<float>(zt), p<int>(z0), p<float>(topp),
                               reinterpret_cast<const uint64_t*>(z64.data_ptr()),
                               reinterpret_cast<const uint64_t*>(z64.data_ptr()), out, p<float>(prob), s);
      }
      mark();
    }
    if (form & 12) {  // P3242 / P3247: the loop's evict_last lines back to the normal priority
      const DLin* rg[3] = {&lco, &lcg, &lcu};
      PLUS_NS::dhead_l2normal(rg, (form & 10) ? 3 : 1, s);
    }
  };
  loop();  // (eager once: one-time device queries of sample_rows before any capture)
  C10_CUDA_CHECK(cudaStreamSynchronize(s));
  cudaGraphExec_t gx = nullptr;
  if (graph) {
    cudaGraph_t gr = nullptr;
    C10_CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    loop();
    C10_CUDA_CHECK(cudaStreamEndCapture(s, &gr));
    C10_CUDA_CHECK(cudaGraphInstantiate(&gx, gr, 0));
    C10_CUDA_CHECK(cudaGraphDestroy(gr));
  }
  std::vector<cudaEvent_t> e(2 * size_t(iters));
  for (auto& x : e) C10_CUDA_CHECK(cudaEventCreate(&x));
  double tot = 0;
  for (int i = 0; i < iters; i++) {
    if (flush) (void)fl.sum();
    C10_CUDA_CHECK(cudaEventRecord(e[2 * size_t(i)], s));
    if (gx) C10_CUDA_CHECK(cudaGraphLaunch(gx, s));
    else loop();
    C10_CUDA_CHECK(cudaEventRecord(e[2 * size_t(i) + 1], s));
    if (kev) {
      C10_CUDA_CHECK(cudaStreamSynchronize(s));
      for (int j = 0; j + 1 < kn; j++) {
        float ms = 0;
        C10_CUDA_CHECK(cudaEventElapsedTime(&ms, ke[size_t(j)], ke[size_t(j) + 1]));
        kms[size_t(j % 6)] += ms;
      }
    }
  }
  C10_CUDA_CHECK(cudaStreamSynchronize(s));
  for (int i = 0; i < iters; i++) {
    float ms = 0;
    C10_CUDA_CHECK(cudaEventElapsedTime(&ms, e[2 * size_t(i)], e[2 * size_t(i) + 1]));
    tot += ms;
  }
  for (auto& x : e) cudaEventDestroy(x);
  for (auto& x : ke) cudaEventDestroy(x);
  if (gx) cudaGraphExecDestroy(gx);
  for (DLin* l : {&lcg, &lcu, &lcd, &lco}) PLUS_NS::dlin_free(*l);
  auto km = torch::empty({6}, torch::kFloat64);
  for (int j = 0; j < 6; j++) km[j] = kms[size_t(j)] / std::max(1, iters);
  return {drafts, dlg, low, torch::tensor({tot / iters}), km};
}
// P3240: g, u bf16 [B, n], the down (codes / scales, dlin layout [128, n]) → fused: dhead_silu_down (pdl as given), else
// dhead_silu_q8 + dlin_gemm (dec2) → y bf16 [B, 128]
torch::Tensor sdn(torch::Tensor g, torch::Tensor u, torch::Tensor codes, torch::Tensor sc, bool fused, bool pdl) {
  auto s = cur();
  const int B = int(g.size(0)), n = int(g.size(1));
  PLUS_NS::DLin L = PLUS_NS::dlin_make(p<uint8_t>(codes), p<uint16_t>(sc), int(codes.size(0)), n, s);
  auto y = torch::full({B, L.n}, 7.f, g.options());
  if (fused) {
    PLUS_NS::dhead_silu_down(p<bf16>(g), p<bf16>(u), B, L, p<bf16>(y), L.n, s, pdl);
  } else {
    auto q = torch::empty({B, n}, g.options().dtype(torch::kUInt8));
    auto qs = torch::empty({B}, g.options().dtype(torch::kFloat32));
    PLUS_NS::dhead_silu_q8(p<bf16>(g), p<bf16>(u), B, n, p<uint8_t>(q), n, p<float>(qs), s);
    PLUS_NS::dlin_gemm(L, p<uint8_t>(q), p<float>(qs), n, B, p<bf16>(y), L.n, s, true, true);
  }
  C10_CUDA_CHECK(cudaStreamSynchronize(s));
  PLUS_NS::dlin_free(L);
  return y;
}
// P3241: L bf16 [B, 3072] (left halves as stored), R bf16 [rows, 3072] + rrow int32 [B], rw [3072], gate / up codes and
// scales (dlin layout [n, 6144]) → fused: dhead_pair_gu (pdl as given), else rmsnorm_pair_q8 + dlin_gemm2 (dec2) →
// [ya, yb] bf16 [B, n]
std::vector<torch::Tensor> pgu(torch::Tensor L, torch::Tensor R, torch::Tensor rrow, torch::Tensor rw, torch::Tensor ca,
                               torch::Tensor sa, torch::Tensor cb, torch::Tensor sb, bool fused, bool pdl) {
  auto s = cur();
  const int B = int(L.size(0)), n = int(L.size(1));
  PLUS_NS::DLin A = PLUS_NS::dlin_make(p<uint8_t>(ca), p<uint16_t>(sa), int(ca.size(0)), 2 * n, s);
  PLUS_NS::DLin Bm = PLUS_NS::dlin_make(p<uint8_t>(cb), p<uint16_t>(sb), int(cb.size(0)), 2 * n, s);
  auto ya = torch::full({B, A.n}, 7.f, L.options()), yb = torch::full({B, Bm.n}, 7.f, L.options());
  if (fused) {
    PLUS_NS::dhead_pair_gu(p<bf16>(L), n, p<bf16>(R), n, p<int>(rrow), p<bf16>(rw), B, 1e-5f, A, Bm, p<bf16>(ya), A.n,
                           p<bf16>(yb), Bm.n, s, pdl);
  } else {
    auto q = torch::empty({B, 2 * n}, L.options().dtype(torch::kUInt8));
    auto qs = torch::empty({B}, L.options().dtype(torch::kFloat32));
    PLUS_NS::rmsnorm_pair_q8(p<bf16>(L), n, nullptr, nullptr, p<bf16>(R), n, p<int>(rrow), p<bf16>(rw), B, n, 1e-5f,
                             p<uint8_t>(q), 2 * n, p<float>(qs), s);
    PLUS_NS::dlin_gemm2(A, Bm, p<uint8_t>(q), p<float>(qs), 2 * n, B, p<bf16>(ya), A.n, p<bf16>(yb), Bm.n, s, true,
                        true);
  }
  C10_CUDA_CHECK(cudaStreamSynchronize(s));
  PLUS_NS::dlin_free(A), PLUS_NS::dlin_free(Bm);
  return {ya, yb};
}
// ---- P3243–P3245 checks: the split forms beside the whole ones ------------------------------------------------------
// P3243: w bf16 bits int16 cpu [n, k], x bf16 cuda [M, k] → [whole [M, n], rows 0 … n/2 − 1, rows n/2 … n − 1] (each
// half a Lin of its own at the whole one's K split, as dfly.cc loads them)
std::vector<torch::Tensor> lsplit(torch::Tensor w, torch::Tensor x) {
  TORCH_CHECK(!w.is_cuda() && w.is_contiguous(), "lsplit: w cpu");
  auto s = cur();
  const int n = int(w.size(0)), k = int(w.size(1)), M = int(x.size(0));
  const uint8_t* wb = reinterpret_cast<const uint8_t*>(w.data_ptr());
  PLUS_NS::Lin F = PLUS_NS::lin_make(PLUS_NS::WMat::BF16, n, k, wb, nullptr);
  PLUS_NS::Lin H0 = PLUS_NS::lin_make(PLUS_NS::WMat::BF16, n / 2, k, wb, nullptr, F.split);
  PLUS_NS::Lin H1 = PLUS_NS::lin_make(PLUS_NS::WMat::BF16, n / 2, k, wb + size_t(n / 2) * k * 2, nullptr, F.split);
  auto yf = torch::empty({M, n}, x.options()), y0 = torch::empty({M, n / 2}, x.options()),
       y1 = torch::empty({M, n / 2}, x.options());
  PLUS_NS::lin_forward(F, p<bf16>(x), p<bf16>(yf), M, s);
  PLUS_NS::lin_forward(H0, p<bf16>(x), p<bf16>(y0), M, s);
  PLUS_NS::lin_forward(H1, p<bf16>(x), p<bf16>(y1), M, s);
  C10_CUDA_CHECK(cudaStreamSynchronize(s));
  PLUS_NS::lin_free(F), PLUS_NS::lin_free(H0), PLUS_NS::lin_free(H1);
  return {yf, y0, y1};
}
// P3244: q_b codes / scales (dlin layout [H·256, k]) on (q8 [M, k], qs [M]); W_UK uk bf16 [H, 512, 192] → [q576 of all
// H heads [M, H, 576], of heads 0 … H/2 − 1 (q_b rows view + uk view), of heads H/2 … H − 1]; rows: positions 4000 + m
std::vector<torch::Tensor> qsplit(torch::Tensor codes, torch::Tensor sc, torch::Tensor q8, torch::Tensor qs,
                                  torch::Tensor uk) {
  auto s = cur();
  const int N = int(codes.size(0)), k = int(codes.size(1)) * 2, M = int(q8.size(0)), H = int(uk.size(0)), Hh = H / 2;
  PLUS_NS::DLin F = PLUS_NS::dlin_make(p<uint8_t>(codes), p<uint16_t>(sc), N, k, s);
  std::vector<PLUS_NS::AttnRow> hr(static_cast<size_t>(M));
  for (int r = 0; r < M; r++) hr[size_t(r)] = PLUS_NS::AttnRow{4000 + r, 0, 0, 4000, 4000 + M - 1};
  auto rows = torch::empty({M * int(sizeof(PLUS_NS::AttnRow))}, q8.options().dtype(torch::kUInt8));
  C10_CUDA_CHECK(cudaMemcpyAsync(rows.data_ptr(), hr.data(), hr.size() * sizeof(PLUS_NS::AttnRow),
                                 cudaMemcpyHostToDevice, s));
  const auto* rp = reinterpret_cast<const PLUS_NS::AttnRow*>(rows.data_ptr());
  auto ob = q8.options().dtype(torch::kBFloat16);
  std::vector<torch::Tensor> out;
  for (int part = -1; part < 2; part++) {  // −1: all heads; 0 / 1: a half
    const int nh = part < 0 ? H : Hh, h0 = part < 0 ? 0 : part * Hh;
    PLUS_NS::DLin L = part < 0 ? F : PLUS_NS::dlin_rows(F, h0 * 256, nh * 256);
    auto qq = torch::empty({M, nh, 256}, ob), q576 = torch::empty({M, nh, 576}, ob);
    PLUS_NS::dlin_gemm(L, p<uint8_t>(q8), p<float>(qs), k, M, p<bf16>(qq), nh * 256, s, true, true);
    PLUS_NS::AttnWkvb w{};
    w.uk_hi = p<bf16>(uk) + size_t(h0) * 512 * 192, w.heads = nh;
    PLUS_NS::attn_q_absorb(p<bf16>(qq), w, rp, M, 1e7f, p<bf16>(q576), s);
    out.push_back(q576);
  }
  C10_CUDA_CHECK(cudaStreamSynchronize(s));
  PLUS_NS::dlin_free(F);
  return out;
}
// P3246: a layer's post-attention norms + MLP as dfly.cc runs them on M rows — form 0: rmsnorm2_q8, dlin_gemm2 (dec2,
// PDL), dhead_silu_q8, dlin_gemm; 1: dhead_mlppk. codes / scales: mlp gate, up [4608, 3072], down [3072, 4608] (dlin
// layout); a (the all-reduced attention output), b (the residual) [M, 3072], w1 / w2 [3072]. iters calls (a 96 MiB read
// before each when flush; graph: captured once, replayed) → [out, sum_out, gate, up, y, ms a call]
std::vector<torch::Tensor> mlp(std::vector<torch::Tensor> codes, std::vector<torch::Tensor> scs, torch::Tensor a,
                               torch::Tensor b, torch::Tensor w1, torch::Tensor w2, int form, int iters, bool flush,
                               bool graph) {
  auto ps = c10::cuda::getStreamFromPool();
  c10::cuda::CUDAStreamGuard guard(ps);
  auto s = cur();
  std::vector<PLUS_NS::DLin> L(3);
  for (int i = 0; i < 3; i++)
    L[size_t(i)] = PLUS_NS::dlin_make(p<uint8_t>(codes[size_t(i)]), p<uint16_t>(scs[size_t(i)]),
                                      int(codes[size_t(i)].size(0)), int(codes[size_t(i)].size(1)) * 2, s);
  const int M = int(a.size(0)), H = 3072, I = L[0].n;
  auto ob = a.options();
  auto out = torch::zeros({M, H}, ob), sum = torch::zeros({M, H}, ob), yg = torch::zeros({M, I}, ob),
       yu = torch::zeros({M, I}, ob), y = torch::zeros({M, H}, ob);
  auto q = torch::zeros({M, I}, ob.dtype(torch::kUInt8)), qs = torch::zeros({M}, ob.dtype(torch::kFloat32));
  static torch::Tensor fl;
  if (flush && !fl.defined()) fl = torch::ones({24 << 20}, ob.dtype(torch::kFloat32));
  auto one = [&]() {
    if (form == 1) {
      PLUS_NS::dhead_mlppk(p<bf16>(a), p<bf16>(w1), p<bf16>(b), p<bf16>(w2), M, 1e-5f, p<bf16>(out), p<bf16>(sum),
                           p<uint8_t>(q), p<float>(qs), L[0], L[1], L[2], p<bf16>(yg), p<bf16>(yu), p<bf16>(y), s);
      return;
    }
    PLUS_NS::rmsnorm2_q8(p<bf16>(a), p<bf16>(w1), nullptr, p<bf16>(b), p<bf16>(w2), M, H, 1e-5f, p<bf16>(out),
                         p<bf16>(sum), p<uint8_t>(q), H, p<float>(qs), s);
    PLUS_NS::dlin_gemm2(L[0], L[1], p<uint8_t>(q), p<float>(qs), H, M, p<bf16>(yg), I, p<bf16>(yu), I, s, true, true);
    PLUS_NS::dhead_silu_q8(p<bf16>(yg), p<bf16>(yu), M, I, p<uint8_t>(q), I, p<float>(qs), s);
    PLUS_NS::dlin_gemm(L[2], p<uint8_t>(q), p<float>(qs), I, M, p<bf16>(y), H, s, true, true);
  };
  one();
  C10_CUDA_CHECK(cudaStreamSynchronize(s));
  cudaGraphExec_t gx = nullptr;
  if (graph) {
    cudaGraph_t gr = nullptr;
    C10_CUDA_CHECK(cudaStreamBeginCapture(s, cudaStreamCaptureModeThreadLocal));
    one();
    C10_CUDA_CHECK(cudaStreamEndCapture(s, &gr));
    C10_CUDA_CHECK(cudaGraphInstantiate(&gx, gr, 0));
    C10_CUDA_CHECK(cudaGraphDestroy(gr));
  }
  std::vector<cudaEvent_t> ev(2 * size_t(iters));
  for (auto& e : ev) C10_CUDA_CHECK(cudaEventCreate(&e));
  for (int i = 0; i < iters; i++) {
    if (flush) (void)fl.sum();
    C10_CUDA_CHECK(cudaEventRecord(ev[2 * size_t(i)], s));
    if (gx) C10_CUDA_CHECK(cudaGraphLaunch(gx, s));
    else one();
    C10_CUDA_CHECK(cudaEventRecord(ev[2 * size_t(i) + 1], s));
  }
  C10_CUDA_CHECK(cudaStreamSynchronize(s));
  double tot = 0;
  for (int i = 0; i < iters; i++) {
    float ms = 0;
    C10_CUDA_CHECK(cudaEventElapsedTime(&ms, ev[2 * size_t(i)], ev[2 * size_t(i) + 1]));
    tot += ms;
  }
  for (auto& e : ev) cudaEventDestroy(e);
  if (gx) cudaGraphExecDestroy(gx);
  for (auto& l : L) PLUS_NS::dlin_free(l);
  return {out, sum, yg, yu, y, torch::tensor({tot / std::max(1, iters)})};
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("mlp", &mlp);
  m.def("lsplit", &lsplit);
  m.def("qsplit", &qsplit);
  m.def("pgu", &pgu);
  m.def("sdn", &sdn);
  m.def("lcloop", &lcloop);
  m.def("lco", &lco);
  m.def("headq", &headq);
  m.def("lists", &lists);
  m.def("scale", &scale);
  m.def("lcadd", &lcadd);
  m.def("conf", &conf);
  m.def("qrows", &qrows);
  m.def("rtn_fp8", &rtn_fp8);
  m.def("rtn_bf16", &rtn_bf16);
  m.def("dlin", &dlin);
  m.def("act", &act);
  m.def("i4time", &i4time);
  m.def("rms", &rms);
  m.def("silu", &silu);
  m.def("scl", &scl);
  m.def("actp", &actp);
  m.def("prep", &prep);
  m.def("pair", &pair);
  m.def("norm2", &norm2);
  m.def("lists_all", &lists_all);
  m.def("gate3", &gate3);
  m.def("g2x_rep", &g2x_rep);
  m.def("chain", &chain);
}
