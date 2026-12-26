// indexpool.cpp — tests/test_idx_select.py: the IndexPool selection (engine/src/kernels/indexpool) on caller-owned
// tensors — idx_select (this rank's lists), the score kernels alone, P2114's stage profile. Arguments are tensors; the
// key cache is a uint8 [slots, pages, 8448] pool (HY4's binding, the selection part).
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <vector>

#include "kernels/indexpool/indexpool.h"
#include "model/patches.h"

namespace {
using PLUS_NS::bf16;
cudaStream_t st() { return c10::cuda::getCurrentCUDAStream().stream(); }
template <class T>
T* P(const torch::Tensor& t) { return reinterpret_cast<T*>(t.data_ptr()); }
const PLUS_NS::IdxSeq* S(const torch::Tensor& s) {
  TORCH_CHECK(s.dtype() == torch::kInt32 && s.dim() == 2 && s.size(1) == 4 && s.is_contiguous());
  return P<const PLUS_NS::IdxSeq>(s);
}
// pool uint8 [slots, pages, 8448], tail bf16 [slots, 16, 128]
PLUS_NS::IdxCache C(const torch::Tensor& pool, const torch::Tensor& tail, int rank, int nrank) {
  TORCH_CHECK(pool.dim() == 3 && pool.size(2) == PLUS_NS::kIdxPage && tail.size(1) == PLUS_NS::kIdxRing);
  PLUS_NS::IdxCache c;
  c.pool = P<uint8_t>(pool), c.tail = P<bf16>(tail), c.slot_pages = pool.size(1), c.rank = rank, c.nrank = nrank;
  return c;
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("set_patch", [](const std::string& n, bool on) { PLUS_NS::patch::set(n, on); });
  m.def("ws_bytes", [](int rows, int max_pos, int nrank) { return int64_t(PLUS_NS::idx_ws_bytes(rows, max_pos, nrank)); });
  m.def("score_ld", [](int max_pos, int rank, int nrank) { return PLUS_NS::idx_score_ld(max_pos, rank, nrank); });
  // cand [M, 512, 2] int32 (key bits, g)
  m.def("select", [](torch::Tensor q8, torch::Tensor wq, torch::Tensor seqs, int max_pos, torch::Tensor pl,
                     torch::Tensor tail, int rank, int nrank, torch::Tensor cand, torch::Tensor ws) {
    PLUS_NS::idx_select(P<const uint8_t>(q8), P<const float>(wq), S(seqs), int(seqs.size(0)), int(q8.size(0)), max_pos,
                        C(pl, tail, rank, nrank), P<PLUS_NS::IdxCand>(cand), ws.data_ptr(), size_t(ws.numel()), st());
  });
  // the scores alone (the defaults' prefill kernel: P2116's keys-as-A) → L [rows, ldl]
  m.def("score2_into", [](torch::Tensor q8, torch::Tensor wq, torch::Tensor seqs, int r0, int rows, int max_pos,
                          torch::Tensor pl, torch::Tensor tail, int rank, int nrank, torch::Tensor L) {
    PLUS_NS::idx_score_p330(P<const uint8_t>(q8), P<const float>(wq), S(seqs), int(seqs.size(0)), r0, rows, max_pos,
                            C(pl, tail, rank, nrank), P<float>(L), int(L.size(1)), st());
  });
  m.def("p330_st", [](int s, int rows, int min_n) { PLUS_NS::idx_p330_st(s, rows, min_n); });
  m.def("p2126_force", [](int r, int room) { PLUS_NS::idx_p2126_force(r, room); });
  // P2114 stage by stage: [sample score, T0, main score, select, main score keeping nothing] ms
  m.def("p330_prof", [](torch::Tensor q8, torch::Tensor wq, torch::Tensor seqs, int max_pos, torch::Tensor pl,
                        torch::Tensor tail, int rank, int nrank, torch::Tensor cand, torch::Tensor ws) {
    float ms[5];
    PLUS_NS::idx_p330_prof(P<const uint8_t>(q8), P<const float>(wq), S(seqs), int(seqs.size(0)), int(q8.size(0)),
                           max_pos, C(pl, tail, rank, nrank), P<PLUS_NS::IdxCand>(cand), ws.data_ptr(),
                           size_t(ws.numel()), st(), ms);
    return std::vector<double>(ms, ms + 5);
  });
}
