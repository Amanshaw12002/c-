# CMakeProject2 — Transformer Language Model

## What this is
A from-scratch autoregressive transformer language model in C++/CUDA. Trains on a text corpus, learns BPE tokenization, and generates text. Built with cuBLAS for GPU-accelerated matrix operations.

## Current phase
Phases 1–19 complete.
- Phase 3: RMSNorm, RoPE, KV-cache
- Phase 4: Sequence training, instruction tuning (loss masking), repetition penalty
- Phase 5: GPU attention kernels (CUDA — scores, softmax, context)
- Phase 6: DPO preference optimization with frozen reference model
- Phase 7: Architecture upgrades — GQA (16q/4kv heads), SwiGLU FFN (W1·silu×W3→W2), GPU Adam kernel, 1024-dim 16-layer 2048-ctx model
- Phase 8: Tiled attention kernels — fixes seqLen>1024 crash; shared-memory 16×16 tiled Q·Kᵀ, parallel-reduction softmax (256 threads/row), tiled A·V
- Phase 9: FP16 mixed precision — `Matrix::enableFP16()` uses `cublasGemmEx` with tensor cores, accumulates in FP32; enabled via `cfg.useFP16=true`
- Phase 10: Gradient checkpointing — `TransformerBlock::setGradCheckpoint(true)` saves only layer input + dropout masks during forward, recomputes activations in backward; enabled via `cfg.gradCheckpoint=true`
- Phase 11: Fused QKV projection — replaced per-head Wqs/Wks/Wvs with single `Wq[dim×dim]`, `Wk[kvDim×dim]`, `Wv[kvDim×dim]`; 3 GEMMs per layer instead of numHeads+2×numKVHeads; forward splits fused output into per-head for GPU attention; backward accumulates gradients into fused tensors; save/load uses WQ/WK/WV tags
- Phase 12: GPU buffer caching + batched backward GEMMs — `multiplyBatchTranspose` (one GEMM for all backward input-grad passes, replacing per-token loops); persistent `d_grad` in Adam (no malloc/free per update); `fp16WeightsDirty` flag (weight FP16 re-conversion only after Adam, not every forward call); static attention scratch buffers (5 permanent device allocations for Q/K/V/S/ctx, replacing 5 malloc/frees per head per call); cached `d_input_hp` __half buffer in FP16 path
- Phase 13: GPU weight gradient accumulation — `Matrix::adamUpdateGEMM(dOut, input, lr)` computes `W_grad = dOut^T × input` via one `cublasSgemm` (OP_N/OP_T, col-major identity), then runs Adam; replaces O(seqLen×dim²) CPU triple-loops in Wo/Wq/Wk/Wv (TransformerBlock), W1/W2/W3 (FeedForwardNetwork), and Wo (OutputLayer); flat tensors for Wq/Wk/Wv now assembled once and reused for both weight-grad GEMM and input-grad GEMM
- Phase 14: (reserved for sentencepiece — pending git clone approval)
- Phase 15: Flash Attention 2 — `gpuFlashCausalAttention` / `gpuFlashCausalAttentionBwd`; three new CUDA kernels (fa2FwdKernel, fa2BwdDqKernel, fa2BwdDkvKernel); O(N) HBM traffic vs O(N²) for naive approach; eliminates stored N×N weight matrix, stores only L[N] log-sum-exp normaliser per head; backward recomputes P_ij on-the-fly; replaces the last CPU attention backward loop (previously the only remaining CPU-side backward work)
- Phase 16: safetensors format — `Model::saveSafetensors` / `loadSafetensors`; binary F32 + JSON header with shape/dtype metadata; architecture mismatch detected at load time from header; Trainer checkpoint now writes `.safetensors`, falls back to legacy `.txt` on load; readable by Python/HuggingFace tools
- Phase 19: fused multi-head FA2 — `gpuFlashCausalAttentionFused`/`FusedBwd` launch all heads at once (grid.y = query head, GQA mapping in-kernel) on fused-layout tensors (Q/O [N,H*d], K/V [N,KV*d], L [H*N]); replaces 16 per-head kernel calls + transfers per layer per direction with one, and deletes every per-head split/concat/accumulate CPU loop in TransformerBlock; dK/dV under GQA written to per-query-head scratch then summed by `gqaReduceKernel` (no write races); block caches collapsed to fused 2D (`lastKf`/`lastVf`/`lastAttnLf`; `lastConcat` doubles as FA2 output O for backward). Next: device-resident residual stream (RMSNorm/residual/RoPE/dropout kernels, activations never leave GPU between layers)
- Phase 18: fast checkpoint I/O + resume fixes — `Matrix::setWeightsFlat`/`getWeightsFlat` (one memcpy per tensor instead of rows×cols `at()` calls; checkpoint load minutes→seconds); main.cpp resume/DPO gates accept `model.safetensors` OR legacy `model.txt` (Trainer stopped writing model.txt in Phase 16, so resume was silently broken once the legacy file was gone); DPOTrainer loads either format by extension. Next candidate: GPU-resident activations (keep residual stream on device across layers; RMSNorm/residual/RoPE/dropout kernels; per-head splits as device pointer offsets)
- Phase 17: convergence + eval fixes — (1) final RMSNorm (`Model::finalNorm`, parameter-free) before OutputLayer: without it the un-normalized residual stream saturated logits at ±10 from init (loss ~12 vs ln(vocab)≈3), model could never converge; (2) `clearKVCache()` before each example in `Trainer::evalLoss`/`evalInstructLoss`: eval uses the inference (KV-cache) path and the cache was never cleared — corrupted val loss and eventually overflowed the 4096-entry RoPE table (access-violation crash, exit code 5, ~epoch 20); (3) pre-training switched from per-prefix `trainStep` (one full forward/backward per target token) to sequence training over non-overlapping context windows via `trainInstructEpoch` with all-ones loss weights — ~seqLen× faster per epoch; tiny corpora may leave the val split empty, so checkpointing gates on train loss then; (4) `std::unitbuf` on cout so logs survive crashes

## Active hyperparameters (ModelConfig.h / main.cpp)
- dimension: 1024
- numHeads: 16
- numKVHeads: 4  (GQA — 4 query heads share each KV head)
- numLayers: 16
- contextLength: 2048
- dropout: 0.1
- peakLR: 3e-4
- minLR: 1e-5
- warmupSteps: 400
- totalSteps: 20000
- bpeMerges: 1000
- repPenalty: 1.3
- useFP16: false  (set true to enable Phase 9 tensor-core GEMMs, needs CUDA 10.1+, SM 7.0+)
- gradCheckpoint: false  (set true to enable Phase 10, trades ~numLayers× memory for extra forward)

## Architecture

```
Input tokens
    → Embedding (vocabSize × dim)
    → TransformerBlock × 16
        RMSNorm → MultiHead Attention (16q/4kv heads GQA, RoPE, causal masked, GPU kernels) → residual
        RMSNorm → FeedForwardNetwork SwiGLU (W1·silu×W3→W2, hiddenDim=⌈8d/3⌉ rounded to 64) → residual
    → final RMSNorm (parameter-free — Phase 17)
    → OutputLayer (dim → vocabSize logits)
    → softmax → cross-entropy loss
```

## Training modes (detected from data/ files)
| Files present | Mode |
|---|---|
| `training.txt` only | Pre-training (sliding window) |
| `instruct.txt` | Instruction tuning (USER:/ASSISTANT: format, loss masked on prompt) |
| `preference.txt` + `model.txt` | DPO (PROMPT:/CHOSEN:/REJECTED: format) |

## File map

| File | Owns |
|---|---|
| `include/ModelConfig.h` | Single config struct — all hyperparameters live here |
| `src/main.cpp` | Entry point: BPE (once), mode detection, train loop, inference |
| `src/Model.cpp` | Assembles all components, forward/forwardAll/backward/backwardSeq/generate/save/load |
| `src/Trainer.cpp` | Pre-train + instruct-tune loops, LR warmup+cosine, eval, checkpointing |
| `src/DPOTrainer.cpp` | DPO: policy + frozen reference, trainStep, save/load |
| `src/TransformerBlock.cpp` | RMSNorm, RoPE, KV-cache, GPU causal attention, fused QKV, FFN, Adam |
| `src/FeedForwardNetwork.cpp` | SwiGLU: W1→silu×W3→dropout→W2, Adam for W1/W2/W3 |
| `src/Matrix.cu` | cuBLAS ops + CUDA attention kernels + Phase 12 buffer caching |
| `src/Embedding.cpp` | Token embedding table, Adam sparse update |
| `src/OutputLayer.cpp` | Linear projection to vocab logits, forwardAll/backwardInputAll/updateWeightsSeq |
| `src/LayerNorm.cpp` | RMSNorm forward + backward |
| `src/BPETrainer.cpp` | BPE training (1000 merges), saves vocab.json + merges.json |
| `src/Tokenizer.cpp` | Loads BPE vocab/merges, encode (BOS/EOS), decode (stops at EOS) |
| `src/Dataset.cpp` | Sliding window, instruct examples, preference structs, train/val split |
| `src/CrossEntropyLoss.cpp` | -log(p), clamped at 1e-7 |

## Key design decisions

**RMSNorm**: replaces LayerNorm — no mean subtraction, just RMS scaling. Faster and equally stable.

**RoPE**: rotary position embeddings applied to Q and K before attention. Precomputed [4096 × headDim] tables. Inverse rotation applied to dQ/dK in backward.

**KV-cache**: training uses full attention; inference appends K/V per step, attends over full cache history. `clearKVCache()` called before each new sequence.

**GPU attention**: three tiled CUDA kernels — `tiledAttnScoresKernel` (Q·Kᵀ + causal mask, 16×16 tiles), `tiledAttnSoftmaxKernel` (row-wise, 256-thread parallel reduction), `tiledAttnContextKernel` (A·V, 16×16 tiles). Scratch buffers (d_Q/K/V/S/ctx) are static persistent allocations (Phase 12).

**Fused QKV**: single `Wq[dim×dim]`, `Wk[kvDim×dim]`, `Wv[kvDim×dim]` matrices. 3 GEMMs per layer instead of numHeads+2×numKVHeads=20. Forward splits the fused output into per-head slices for GPU attention; backward accumulates per-head gradients back into fused weight matrices.

**Sequence training**: `forwardAll()` returns logits for all positions; `updateWeightsSeq()` + `backwardSeq()` accumulate gradients in one Adam step across masked positions. Pre-training also uses this path (Phase 17): corpus is cut into non-overlapping context-length windows with loss weight 1.0 at every position.

**Eval clears KV cache**: `evalLoss`/`evalInstructLoss` run the inference path, so they call `model.clearKVCache()` before every example. Any new code that calls `forward(ids, false)` or `forwardAll(ids, false)` must clear the cache first or attention reads stale history and RoPE positions eventually overflow the 4096-entry table.

**Batched backward GEMMs**: `multiplyBatchTranspose()` computes W^T × grad in one cuBLAS SGEMM (CUBLAS_OP_N/CUBLAS_OP_N, m=cols/n=batch/k=rows). Used in all backward input-gradient passes (Wo, Wq, Wk, Wv, W1, W2, W3). Replaces seqLen separate `multiplyTranspose` calls per matrix per layer.

**DPO**: policy and reference both loaded from same checkpoint. margin = β·((logπ_w − logref_w) − (logπ_l − logref_l)); loss = −log σ(margin); w = β·(1−σ). Reference never updated.

**Adam per-component**: each component owns its own moment vectors and persistent `d_grad` buffer (allocated alongside d_m/d_v on first update, never freed). Optimizer change = touch TransformerBlock, FeedForwardNetwork, OutputLayer, Embedding.

**Save/load**: EMBEDDING → OUTPUT_WO → per-layer WQ/WK/WV/WO/FFN_W1/FFN_W2/FFN_W3. Adam moments not saved.

**BPE runs once**: vocab.json/merges.json checked before training. If present, skipped to keep token IDs stable across runs.

**Special tokens**: PAD=0, BOS=1, EOS=2. Hardcoded in BPETrainer and Tokenizer.

## Build
```
build.bat          # configure + build debug
build.bat release  # configure + build release
```
Requires: CMake 3.8+, CUDA Toolkit, MSVC. `VsDevCmd.bat -arch=amd64` is called automatically in build.bat.
Build only works via existing CMakeCache (`cmake --build out/build/x64-Release`). Reconfigure fails due to x86/x64 linker conflict in CMake's CUDA test — pre-existing env issue.
A bare `cmake --build` from a plain shell fails at link with LNK2001 (missing MSVC runtime lib paths) — run it inside the VS dev environment: `cmd /c '"...\VsDevCmd.bat" -arch=amd64 >nul 2>&1 && cmake --build out/build/x64-release'`.

## Data paths (hardcoded in main.cpp)
- Corpus: `CMakeProject2/data/training.txt`
- Instruct: `CMakeProject2/data/instruct.txt`
- Preference: `CMakeProject2/data/preference.txt`
- Checkpoint dir: `CMakeProject2/data/`
- Vocab: `CMakeProject2/data/vocab.json`
- Model: `CMakeProject2/data/model.txt`
- DPO model: `CMakeProject2/data/model_dpo.txt`

## What NOT to do
- Do not merge Matrix.cu with other files — it must be compiled by nvcc
- Do not change token IDs for PAD/BOS/EOS (hardcoded as 0/1/2 in multiple places)
- Do not call Matrix::at() in tight loops — triggers full GPU sync on next op
- Do not add constructor to TransformerBlock without passing numHeads — it comes from ModelConfig

## Known limitations
- FA2 dK/dV kernel iterates i=j..N which is serial per-block (could be further parallelised); heads are batched in one launch since Phase 19
- No loss scaling for FP16 gradients (only forward uses FP16; backward is FP32)
- Gradient checkpointing recomputes with new dropout (different random mask vs. original forward); saves the MASKS before clearing to restore them accurately
- Static attention scratch buffers (s_attn_Q/K/V/S/ctx) are never freed — acceptable for a single-GPU training process lifetime
- Weight gradient accumulation loops moved to GPU via `adamUpdateGEMM` (Phase 13); only remaining CPU-side backward work is the attention score gradient loop
