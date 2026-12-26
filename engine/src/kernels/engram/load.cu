// load.cu — Engram table rows of one rank (engram.h engram_table_load): rows [row0, row1) of the stored BF16 table,
// read in pieces of whole rows on 8 threads, each through its own pinned staging buffer (mapped for the GPU): with
// O_DIRECT (no page cache) the piece's byte span widened to 4 KiB (the rows start inside the buffer); if the file system
// refuses O_DIRECT, buffered pread with POSIX_FADV_DONTNEED after each piece; on a node without the checkpoint
// (cluster.weights_on) the same bytes over the link (core/weights.h weights_read). The destination is
// cudaMallocManaged memory (preferred location + accessed by this GPU, HY4's mode 2): form bf16 copies the piece, form
// fp8 converts it on the GPU straight from the staging buffer (k_fp8_rows: hy41_ref.fp8_rows bit-exact). Host memory
// in flight: 8 staging buffers of one piece (~30 MiB) each, never the rank's whole BF16 half.
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <string>
#include <thread>
#include <vector>

#include "core/log.h"
#include "core/weights.h"
#include "kernels/engram/engram.h"

namespace hy41 {
namespace {

constexpr int64_t kPieceRows = 163840;  // 30 MiB of bf16 rows (a multiple of 64 rows: whole 4 KiB pages)
int64_t g_piece_rows = 0;               // tests: engram_table_piece_rows

// one warp a row: s = bf16(max(amax, bf16(1e-12)) / 448) (IEEE division), q_i = e4m3_rne(clamp(bf16(x_i / s), ±448))
__global__ void __launch_bounds__(256) k_fp8_rows(const bf16* __restrict__ src, int64_t m, uint8_t* __restrict__ q,
                                                  bf16* __restrict__ s) {
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int64_t row = int64_t(blockIdx.x) * 8 + warp;
  if (row >= m) return;
  const bf16* x = src + row * kEngramDim;
  float v[3], a = 0.f;
#pragma unroll
  for (int u = 0; u < 3; u++) {
    v[u] = __bfloat162float(x[lane + 32 * u]);
    a = fmaxf(a, fabsf(v[u]));
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1) a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, off));  // exact, any order
  // torch clamp(min=1e-12) on a bf16 tensor compares with bf16(1e-12) (= max(amax, 1e-12) rounded: amax is bf16)
  const float lo = __bfloat162float(__float2bfloat16_rn(1e-12f));
  const bf16 sb = __float2bfloat16_rn(__fdiv_rn(fmaxf(a, lo), 448.f));
  const float sf = __bfloat162float(sb);
#pragma unroll
  for (int u = 0; u < 3; u++) {
    const float y = fminf(fmaxf(__bfloat162float(__float2bfloat16_rn(__fdiv_rn(v[u], sf))), -448.f), 448.f);
    q[row * kEngramDim + lane + 32 * u] = __nv_cvt_float_to_fp8(y, __NV_SATFINITE, __NV_E4M3);
  }
  if (lane == 0) s[row] = sb;
}

}  // namespace

void engram_table_piece_rows(int64_t rows) { g_piece_rows = rows > 0 ? rows : 0; }

EngramTable engram_table_load(const std::string& path, uint64_t data_off, int64_t row0, int64_t row1, int form) {
  if (row0 < 0 || row1 <= row0 || (form != kEngramBf16 && form != kEngramFp8) || (data_off & 1))
    qlog::fail("engram", "table load: rows [%lld, %lld) form %d data offset %llu", (long long)row0, (long long)row1,
               form, (unsigned long long)data_off);
  EngramTable t;
  t.form = form, t.row0 = row0, t.row1 = row1;
  const int64_t n = row1 - row0;
  const bool link = weights_from_link();  // the file is on the other node: its bytes over the link
  const int fd = link ? -1 : open(path.c_str(), O_RDONLY);
  if (!link && fd < 0) qlog::fail("engram", "cannot open %s", path.c_str());

  // destination: bf16 rows [n][96], or e4m3 [n][96] then the scales bf16 [n] (n·96 is a multiple of 32: aligned)
  const size_t bytes = form == kEngramBf16 ? size_t(n) * kEngramRowB : size_t(n) * (kEngramDim + 2);
  uint8_t* dev = nullptr;
  int d = 0;
  CUDA_CHECK(cudaGetDevice(&d));
  CUDA_CHECK(cudaMallocManaged(&dev, bytes));
  cudaMemLocation loc{};
  loc.type = cudaMemLocationTypeDevice, loc.id = d;
  CUDA_CHECK(cudaMemAdvise(dev, bytes, cudaMemAdviseSetPreferredLocation, loc));
  CUDA_CHECK(cudaMemAdvise(dev, bytes, cudaMemAdviseSetAccessedBy, loc));
  t.alloc = dev, t.rows = dev;
  if (form == kEngramFp8) t.scale = reinterpret_cast<const bf16*>(dev + size_t(n) * kEngramDim);
  uint8_t* q = dev;
  bf16* sc = reinterpret_cast<bf16*>(dev + size_t(n) * kEngramDim);

  constexpr uint64_t kAl = 4096;
  const int64_t P = g_piece_rows > 0 ? g_piece_rows : kPieceRows;
  const uint64_t stage_b = uint64_t(P) * kEngramRowB + 2 * kAl;  // a piece widened to 4 KiB on both ends
  const int64_t npieces = (n + P - 1) / P;
  const int nth = int(std::min<int64_t>(8, npieces));
  int dfd = link ? -1 : open(path.c_str(), O_RDONLY | O_DIRECT);
  t.direct = dfd >= 0;
  std::atomic<int64_t> next{0};
  std::atomic<bool> refused{false};
  const auto t0 = std::chrono::steady_clock::now();
  auto worker = [&](bool direct) {
    uint8_t* stage = nullptr;
    uint8_t* stage_d = nullptr;
    cudaStream_t st;
    CUDA_CHECK(cudaHostAlloc(&stage, stage_b, cudaHostAllocMapped | cudaHostAllocPortable));
    CUDA_CHECK(cudaHostGetDevicePointer((void**)&stage_d, stage, 0));
    CUDA_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    for (int64_t i; (i = next.fetch_add(1)) < npieces;) {
      const int64_t r = i * P, m = std::min(P, n - r);
      const uint64_t b = data_off + uint64_t(row0 + r) * kEngramRowB, len = uint64_t(m) * kEngramRowB, e = b + len;
      uint64_t at = 0;  // where the rows start in the staging buffer
      if (link) {
        weights_read(path, stage, len, b);
      } else if (direct) {
        const uint64_t ab = b & ~(kAl - 1), ae = (e + kAl - 1) & ~(kAl - 1);
        at = b - ab;
        for (uint64_t done = 0; done < e - ab;) {  // the rows' bytes; the pad past them may be cut by the file's end
          const ssize_t got = pread(dfd, stage + done, ae - ab - done, ab + done);
          if (got < 0) {
            refused = true;
            break;
          }
          if (got == 0) qlog::fail("engram", "%s ends inside the table (@%llu)", path.c_str(),
                                   (unsigned long long)(ab + done));
          done += uint64_t(got);
        }
        if (refused) break;
      } else {
        for (uint64_t done = 0; done < len;) {
          const ssize_t got = pread(fd, stage + done, len - done, b + done);
          if (got <= 0) qlog::fail("engram", "read failed: %s @%llu", path.c_str(), (unsigned long long)(b + done));
          done += uint64_t(got);
        }
        posix_fadvise(fd, b, len, POSIX_FADV_DONTNEED);
      }
      if (form == kEngramBf16) {
        CUDA_CHECK(cudaMemcpyAsync(dev + size_t(r) * kEngramRowB, stage + at, len, cudaMemcpyHostToDevice, st));
      } else {
        k_fp8_rows<<<unsigned((m + 7) / 8), 256, 0, st>>>(reinterpret_cast<const bf16*>(stage_d + at), m,
                                                          q + size_t(r) * kEngramDim, sc + r);
        CUDA_CHECK(cudaGetLastError());
      }
      CUDA_CHECK(cudaStreamSynchronize(st));  // the staging buffer is free again
    }
    CUDA_CHECK(cudaStreamDestroy(st));
    cudaFreeHost(stage);
  };
  auto run = [&](bool direct) {
    std::vector<std::thread> th;
    for (int i = 0; i < nth; i++) th.emplace_back(worker, direct);
    for (auto& x : th) x.join();
  };
  run(t.direct);
  if (t.direct && refused) {  // O_DIRECT not supported here: start over buffered
    t.direct = false;
    next = 0;
    run(false);
  }
  t.load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  if (dfd >= 0) close(dfd);
  if (fd >= 0) close(fd);
  return t;
}

void engram_table_free(EngramTable& t) {
  if (t.alloc) cudaFree(t.alloc);
  t = EngramTable{};
}

}  // namespace hy41
