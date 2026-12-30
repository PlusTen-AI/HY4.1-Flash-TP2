// attnd.cpp — tests/test_attn_dec.py: the decode / verify attention + IndexPool path of a step on caller-owned tensors
// (attn_prep, attn_core, attn_ring_store, attn_merge2, attn_out; idx_proj_epi, idx_pool, idx_query, idx_select,
// idx_merge), each on the current stream (capturable into a CUDA graph). Arguments are device pointers (int) and plain
// values.
#include <c10/cuda/CUDAStream.h>
#include <torch/extension.h>

#include <stdexcept>
#include <string>

#include "kernels/attn/attn.h"
#include "kernels/indexpool/indexpool.h"
#include "model/patches.h"

using namespace PLUS_NS;

namespace {
template <typename T>
T* ptr(int64_t p) { return reinterpret_cast<T*>(p); }
cudaStream_t cur() { return c10::cuda::getCurrentCUDAStream().stream(); }
AttnCache cache(int64_t kv, int64_t rows, int ring, int split, int rank) {
  AttnCache c;
  c.kv = ptr<bf16>(kv), c.rows = rows, c.ring = ring, c.split = split, c.rank = rank;
  return c;
}
IdxW iw(int64_t tkn, int64_t pool, int64_t ape, int64_t kn, int64_t inv) {
  IdxW w;
  w.tk_norm = ptr<const bf16>(tkn), w.pool = ptr<const float>(pool), w.ape = ptr<const float>(ape);
  w.key_norm = ptr<const float>(kn), w.inv = ptr<const float>(inv);
  return w;
}
IdxCache ic(int64_t pool, int64_t tail, int64_t pages, int rank) {
  IdxCache c;
  c.pool = ptr<uint8_t>(pool), c.tail = ptr<bf16>(tail), c.slot_pages = pages, c.rank = rank, c.nrank = 2;
  return c;
}
}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("patch", [](const std::string& n, bool on) { patch::set(n, on); });
  m.def("patch_on", [](const std::string& n) { return patch::on(n); });
  m.def("dec_step", [](bool on) { attn_dec_step(on); });
  // --managed: a buffer as the engine's growing caches (model.cc mmalloc: cudaMallocManaged, preferred location +
  // accessed by this GPU); mfree releases it
  m.def("managed", [](int64_t bytes) {
    void* p = nullptr;
    int d = 0;
    cudaGetDevice(&d);
    if (cudaMallocManaged(&p, bytes) != cudaSuccess) throw std::runtime_error("cudaMallocManaged");
    cudaMemLocation loc{};
    loc.type = cudaMemLocationTypeDevice, loc.id = d;
    cudaMemAdvise(p, bytes, cudaMemAdviseSetPreferredLocation, loc);
    cudaMemAdvise(p, bytes, cudaMemAdviseSetAccessedBy, loc);
    return reinterpret_cast<int64_t>(p);
  });
  m.def("mfree", [](int64_t p) { cudaFree(reinterpret_cast<void*>(p)); });
  m.def("ws_bytes", [](int M, int nh, int ld) { return (int64_t)attn_core_ws_bytes(M, nh, ld); });
  // qkv [M, ldq] (c_q raw 1024 | kv raw 576), norms; cache (DSA: rows stored), krow [M, 576]
  m.def("prep", [](int64_t qkv, int ld, int64_t wq, int64_t cq_out, int64_t wkv, int64_t rows, int M, double theta,
                   int64_t kv, int64_t crows, int ring, int split, int rank, int64_t krow, int prep_ring) {
    AttnCache c = cache(kv, crows, ring, split, rank);
    c.prep_ring = prep_ring;
    attn_prep(ptr<const bf16>(qkv), ld, ptr<const bf16>(wq), ptr<bf16>(cq_out), 1024, ptr<const bf16>(qkv) + 1024, ld,
              ptr<const bf16>(wkv), ptr<const AttnRow>(rows), M, float(theta), c, ptr<bf16>(krow), cur());
  });
  m.def("out_merge", [](int64_t pa, int64_t pb, int64_t sink, int64_t uv, int64_t gate, int M, int64_t y) {
    AttnWkvb w;
    w.uv_hi = ptr<const bf16>(uv), w.heads = 16;
    attn_out_merge(ptr<const float>(pa), ptr<const float>(pb), ptr<const float>(sink), w, ptr<const bf16>(gate),
                   16 * kVDim, M, ptr<bf16>(y), 16 * kVDim, cur());
  });
  m.def("core", [](int64_t q, int64_t sink, int64_t list, int ld, int64_t krow, int64_t rows, int M, int64_t kv,
                   int64_t crows, int ring, int split, int rank, int64_t o, int64_t part, int64_t ws) {
    attn_core(ptr<const bf16>(q), 32, 0, 32, ptr<const float>(sink), ptr<const int>(list), ld, ptr<const bf16>(krow),
              ptr<const AttnRow>(rows), M, cache(kv, crows, ring, split, rank), ptr<bf16>(o), nullptr, ptr<float>(part),
              ptr<void>(ws), cur(), false);
  });
  m.def("ring", [](int64_t krow, int64_t rows, int M, int64_t kv, int64_t crows, int ring) {
    attn_ring_store(ptr<const bf16>(krow), ptr<const AttnRow>(rows), M, cache(kv, crows, ring, 1, 0), cur());
  });
  m.def("merge2", [](int64_t pa, int64_t pb, int64_t sink, int M, int64_t o) {
    attn_merge2(ptr<const float>(pa), ptr<const float>(pb), ptr<const float>(sink), M, ptr<bf16>(o), nullptr, cur());
  });
  // o [M, H, 512], uv_hi [H][256][512], gate / y [M, H·256]
  m.def("out", [](int64_t o, int64_t uv, int H, int64_t gate, int M, int64_t y) {
    AttnWkvb w;
    w.uv_hi = ptr<const bf16>(uv), w.heads = H;
    attn_out(ptr<const bf16>(o), w, ptr<const bf16>(gate), H * kVDim, M, ptr<bf16>(y), H * kVDim, cur());
  });
  // ---- IndexPool -----------------------------------------------------------------------------------------------------
  m.def("rope_inv", [](int64_t inv) { idx_rope_inv(ptr<float>(inv), 1e7f, cur()); });
  m.def("proj_epi", [](int64_t y, int M, int64_t tkn, int64_t pool, int64_t ape, int64_t kn, int64_t inv, int64_t kt,
                       int64_t hw) {
    idx_proj_epi(ptr<const float>(y), M, iw(tkn, pool, ape, kn, inv), ptr<bf16>(kt), ptr<bf16>(hw), cur());
  });
  m.def("pool", [](int64_t kt, int64_t seqs, int B, int M, int64_t tkn, int64_t pool, int64_t ape, int64_t kn,
                   int64_t inv, int64_t cpool, int64_t tail, int64_t pages, int rank) {
    idx_pool(ptr<const bf16>(kt), ptr<const IdxSeq>(seqs), B, M, iw(tkn, pool, ape, kn, inv),
             ic(cpool, tail, pages, rank), cur());
  });
  m.def("query", [](int64_t qi, int64_t hw, int64_t seqs, int B, int M, int64_t tkn, int64_t pool, int64_t ape,
                    int64_t kn, int64_t inv, int64_t q8, int64_t wq) {
    idx_query(ptr<const bf16>(qi), ptr<const bf16>(hw), ptr<const IdxSeq>(seqs), B, M, iw(tkn, pool, ape, kn, inv),
              ptr<uint8_t>(q8), ptr<float>(wq), cur());
  });
  m.def("idx_ws", [](int rows, int max_pos) { return (int64_t)idx_ws_bytes(rows, max_pos, 2); });
  m.def("select", [](int64_t q8, int64_t wq, int64_t seqs, int B, int M, int max_pos, int64_t cpool, int64_t tail,
                     int64_t pages, int rank, int64_t cand, int64_t ws, int64_t wsb) {
    idx_select(ptr<const uint8_t>(q8), ptr<const float>(wq), ptr<const IdxSeq>(seqs), B, M, max_pos,
               ic(cpool, tail, pages, rank), ptr<IdxCand>(cand), ptr<void>(ws), size_t(wsb), cur());
  });
  m.def("merge", [](int64_t cand2, int64_t seqs, int B, int M, int64_t idx) {
    idx_merge(ptr<const IdxCand>(cand2), 2, ptr<const IdxSeq>(seqs), B, M, ptr<int>(idx), cur());
  });
}
