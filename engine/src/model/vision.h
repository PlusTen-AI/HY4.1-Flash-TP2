// vision.h — Hy4.1-flash's vision tower (the SigLIP2-So400m-based ViT, 27 blocks × 1152) + its rmsnorm_mlp_adapter on
// a rank that holds it (the table places vit.* there: present()). bf16 as the checkpoint stores it (vit.*, 0.93 GB) and
// as vLLM runs it (the tower is in the quantization config's ignore list).
// Behaviour = vLLM main @ c5b74da vllm/models/hy_v4/common/vision.py (kernels/vision/tower.h has each op's float
// operations and the source lines):
//
//   x      = pixels: the server's resized uint8 image [16 gh][16 gw][3] (gh, gw even: smart_resize's factor 32) →
//            bf16((v − 127.5) / 127.5), patches (c, py, px) = 768 features, row-major (i, j)  — or the processor's
//            bf16 pixel rows as given (encode_rows)
//   r      = bf16(bf16(patch_conv(x)) + b) + bf16(bilinear(pos_table, gh, gw))          [P][1152], P = gh · gw
//   27 ×   n = LayerNorm(r; input_layernorm, 1e-5)
//          q ‖ k ‖ v = bf16(n · Wqkvᵀ + b)                     16 heads × 72, no rotary embedding (use_2d_rope False)
//          r = bf16(r + bf16(attention(q, k, v) · Woᵀ + bo))   one sequence an image, bidirectional, scale 72^-½
//                                                              (vit::attn, FlashAttention-2's form: the official
//                                                              FLASH_ATTN ViT backend)
//          n = LayerNorm(r; post_attention_layernorm);  r = bf16(r + bf16(W2 · gelu(bf16(W1 · n + b1)) + b2))
//   n      = perceive.norm(r)  (RMSNorm, two roundings)
//   y      = bf16(bf16(conv2x2(n)) + b0) → GELU → bf16(bf16(conv1x1(·)) + b2)   [(gh/2)·(gw/2)][3072]
//   out    = per merged row ci: its gw/2 cells, then image_newline                 [(gh/2)·(gw/2 + 1)][3072]
// out() [R][3072] = the input embeddings of the image's R prompt rows, in order: the template's
// `Picture N: <｜hy_image▁start:opensource｜><｜hy_image▁pad:opensource｜><｜hy_image▁end:opensource｜>` with the pad
// (120120) expanded to R pads by the processor (start 120118 and end 120119 stay text rows; the newline column is a
// pad row too — the tower's image_newline vector, never token 120121) — the R rows replace the pads' token embeddings
// (vLLM merge_multimodal_embeddings). The text path's other image rules (the hook's, not here):
// M-RoPE 3D positions for the R rows (vl_model.py get_mrope_input_positions: t = s, h = s + ci, w = s + cj over the
// gw/2 + 1 columns, then the next row's position s + max(gh/2, gw/2 + 1)); Engram skips the 120120 rows
// (engram.py visual_token_ids: no lookup at those rows).
//
// Memory: weights (bf16 0.97 GB as packed: the biased linears hold the bias as one more input column) and buffers of
// its own (out [kMaxOut][3072], the staging rows, the pixel bytes); the call's activations (≤ 16,384 tower rows, ~0.4 GB
// at the largest image) in donors (memory free between steps: the engine's prefill activations), what does not fit
// there in buffers of its own. Nothing grows after construction.
#pragma once
#include <string>
#include <utility>
#include <vector>

#include "core/common.h"
#include "core/weights.h"
#include "kernels/linear/linear.h"
#include "kernels/vision/tower.h"
#include "kernels/vision/vit.h"

namespace PLUS_NS {

class Vision {
 public:
  static constexpr int kMaxPatches = vis::kMaxPatches;  // tower rows an image
  static constexpr int kMaxOut = vis::kMaxOut;          // output rows an image
  static constexpr int kMlpRows = 4096;                 // rows a pass of the tower MLP (its fc1 / GELU buffers)
  struct Init {
    const Weights* w = nullptr;
    cudaStream_t s = nullptr;
    int stage_rows = 0;                            // staging rows (a prefill step's rows)
    std::vector<std::pair<void*, size_t>> donors;  // device memory free between steps (the engine's activations)
  };
  static bool present(const Weights& w);  // the table places vit.* on this rank (else no tower)
  // the prompt rows of an image of gh × gw patches (the processor's vision_token_count)
  static int rows_for(int gh, int gw) { return gh / 2 * (gw / 2 + 1); }
  explicit Vision(const Init& in);
  ~Vision();
  Vision(const Vision&) = delete;
  Vision& operator=(const Vision&) = delete;
  size_t weight_bytes() const { return wbytes_; }
  size_t own_bytes() const { return wbytes_ + obytes_; }  // weights + buffers of its own (device)

  // one image, host uint8 [H][W][3] (H = 16 gh, W = 16 gw, gh and gw even: the processor's resized image) → out()
  // [R][3072], R = rows_for(gh, gw). Throws std::invalid_argument for a size it does not take (not a multiple of 32,
  // more than kMaxPatches patches). Synchronizes the stream before it returns (the caller's pixels are not kept).
  void encode(const uint8_t* rgb, int H, int W);
  // the same from bf16 pixel rows (host bits [gh · gw][768], the processor's pixel_values cast to bf16)
  void encode_rows(const uint16_t* pix, int gh, int gw);
  const bf16* out() const { return out_; }
  int out_rows() const { return out_n_; }
  // out() rows [r0, r0 + n) → staging rows [d0, d0 + n) (the next prompt step's given rows)
  void stage(int r0, int n, int d0);
  const bf16* staging() const { return stage_; }
  int stage_rows() const { return stage_rows_; }

  // tests: copies of the last encode's stages (device bf16): "embed" (the embeddings) [P][1152], "block<i>" (the
  // residual after block i, 0 … 26) [P][1152], "norm" (perceive.norm out) [P][1152], "out" [R][3072]
  void set_taps(bool on) { taps_on_ = on; }
  std::vector<std::pair<std::string, std::pair<const bf16*, std::vector<long>>>> taps() const;
  // tests: the attention's query rows a CTA (vit AttnShape::q_rows: 128 default, 64) — the same bits either way
  void set_q_rows(int q) { q_rows_ = q; }

 private:
  struct Block {
    Lin qkv, o, fc1, fc2;  // all with the bias column (K 1216, 1216, 1216, 4352)
    const bf16 *ln1w = nullptr, *ln1b = nullptr, *ln2w = nullptr, *ln2b = nullptr;
  };
  cudaStream_t s_ = nullptr;
  int stage_rows_ = 0, q_rows_ = 128;
  size_t wbytes_ = 0, obytes_ = 0;
  std::vector<void*> allocs_;
  std::vector<Lin> lins_;
  Lin patch_, m0_, m2_;  // patch conv [1152][768], merger conv 2 × 2 [4608][4608] (columns (ky, kx, c)), 1 × 1 [3072][4608]
  std::vector<Block> B_;
  const bf16 *pbias_ = nullptr, *pos_ = nullptr, *pnorm_ = nullptr, *m0b_ = nullptr, *m2b_ = nullptr,
             *newline_ = nullptr;
  bf16* table_ = nullptr;  // the pixel table [256]
  // the call's buffers (donors or own)
  bf16 *R_ = nullptr, *A_ = nullptr, *N_ = nullptr, *Q3_ = nullptr, *O_ = nullptr, *G_ = nullptr, *H_ = nullptr;
  // persistent: the pixel bytes, the attention tiles, the output, the staging rows
  uint8_t* rgb_ = nullptr;
  int* tiles_ = nullptr;
  bf16 *out_ = nullptr, *stage_ = nullptr;
  int out_n_ = 0;
  bool taps_on_ = false;
  struct Tap {
    bf16* d = nullptr;
    size_t cap = 0;
    std::vector<long> shape;
  };
  std::vector<std::pair<std::string, Tap>> taps_v_;

  void* own(size_t bytes);
  const bf16* vec(const Weights& W, const std::string& name, size_t elems);  // a bf16 tensor of this rank → device
  // <m>.weight [n][k] + <m>.bias [n] for each m (rows concatenated) → a Lin [Σn][kp], bias at column k
  Lin lin_bias(const Weights& W, const std::vector<std::string>& ms, int n, int k, int kp);
  Lin lin_host(const std::vector<uint16_t>& w, int n, int k);
  std::vector<uint16_t> host(const Weights& W, const std::string& name, const std::vector<int64_t>& shape);
  void lin(const Lin& L, const bf16* x, bf16* y, int M);  // row passes of ≤ linear.h kMaxRows
  void tap(const std::string& name, const bf16* src, long rows, long cols);
  void check(int gh, int gw) const;
  void tower(int gh, int gw);  // X (in Q3) → out()
};

}  // namespace PLUS_NS
