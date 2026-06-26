# CMakeProject2 — Transformer Language Model

## What this is
A from-scratch autoregressive transformer language model in C++/CUDA. Trains on a text corpus, learns BPE tokenization, and generates text. Built with cuBLAS for GPU-accelerated matrix operations.

## Current phase
Phase 2 complete (Adam, LR schedule, causal masking, Pre-LN, BPE 1000 merges, save/load all weights including embeddings).
Phase 3 next: KV-cache, RoPE, Flash Attention.

## Active hyperparameters (ModelConfig.h)
- dimension: 128
- numHeads: 8
- numLayers: 4
- contextLength: 256
- dropout: 0.1
- peakLR: 3e-4
- bpeMerges: 1000

## Architecture

```
Input tokens
    → Embedding (vocabSize × dim) + PositionalEncoding (sinusoidal)
    → TransformerBlock × 4
        Pre-LN → MultiHead Attention (8 heads, causal masked) → residual
        Pre-LN → FeedForwardNetwork (dim → 4×dim ReLU → dim) → residual
    → OutputLayer (dim → vocabSize logits)
    → softmax → cross-entropy loss
```

## File map

| File | Owns |
|---|---|
| `include/ModelConfig.h` | Single config struct — all hyperparameters live here |
| `src/main.cpp` | Entry point: BPE (once), tokenize, split, train loop, inference |
| `src/Model.cpp` | Assembles all components, forward/backward/generate/save/load |
| `src/Trainer.cpp` | Training loop, LR warmup+cosine, eval loss, perplexity, checkpointing |
| `src/TransformerBlock.cpp` | Pre-LN attention (causal masked) + FFN + residuals + Adam for attn weights |
| `src/FeedForwardNetwork.cpp` | W1→ReLU→dropout→W2, Adam for W1/W2 |
| `src/Matrix.cu` | cuBLAS GPU matrix ops (multiply, multiplyTranspose, multiplyBatch). Xavier init. Move semantics. |
| `src/Embedding.cpp` | Token embedding table, Adam sparse update, setVector for load |
| `src/OutputLayer.cpp` | Linear projection to vocab logits, Adam update |
| `src/LayerNorm.cpp` | Per-token layer norm + backward |
| `src/BPETrainer.cpp` | BPE training (1000 merges), saves vocab.json + merges.json |
| `src/Tokenizer.cpp` | Loads BPE vocab/merges, encode (BOS/EOS), decode (stops at EOS) |
| `src/Dataset.cpp` | Sliding window examples, train/val split (shuffled, seed=42) |
| `src/PositionalEncoding.cpp` | Sinusoidal PE table, precomputed up to 5000 positions |
| `src/CrossEntropyLoss.cpp` | -log(p), clamped at 1e-7 |

## Key design decisions

**Pre-LayerNorm**: norm happens before attention/FFN, not after residual. Enables stable training at depth. Standard in modern LLMs.

**Causal masking**: future positions set to -1e9 before softmax. Model cannot see tokens it hasn't predicted yet.

**Adam per-component**: each component (TransformerBlock, FeedForwardNetwork, OutputLayer, Embedding) owns its own moment vectors and runs Adam internally. Optimizer change = touch those 4 files.

**Gradient flow**: Trainer calls model.forward() → computes softmax → calls outputLayer.backward() for gradient → calls outputLayer.backwardInput() for hidden gradient → calls model.backward() which runs transformer blocks backward then updates embeddings and output layer.

**Save/load**: saves EMBEDDING section first (vocabSize × dim), then OUTPUT_WO, then per-layer WQ/WK/WV/WO/FFN_W1/FFN_W2. Adam moments are NOT saved (training resumes with fresh moments but correct weights).

**BPE runs once**: vocab.json/merges.json are checked before training. If they exist, BPE is skipped. This ensures token IDs stay consistent across runs so loaded weights remain valid.

**Special tokens**: PAD=0, BOS=1, EOS=2. Reserved before any learned tokens in both BPETrainer and Tokenizer.

## Build
```
build.bat          # configure + build debug
build.bat release  # configure + build release
```
Requires: CMake 3.8+, CUDA Toolkit, MSVC

## Data paths (hardcoded in main.cpp)
- Corpus: `CMakeProject2/data/training.txt`
- Checkpoint dir: `CMakeProject2/data/`
- Vocab: `CMakeProject2/data/vocab.json`
- Model: `CMakeProject2/data/model.txt`

## What NOT to do
- Do not merge Matrix.cu with other files — it must be compiled by nvcc
- Do not change token IDs for PAD/BOS/EOS (hardcoded as 0/1/2 in multiple places)
- Do not call Matrix::at() in tight loops — each call sets gpuWeightsDirty=true, triggering a full GPU sync on the next GPU op
- Do not add constructor to TransformerBlock without passing numHeads — it comes from ModelConfig

## Known limitations / next steps
- Adam weight updates call Matrix::at() in O(seqLen × headDim × dim) loops → slow, needs batched CPU update
- No KV-cache — generation is O(N²)
- Sinusoidal PE → should migrate to RoPE for longer context
- No mixed precision (all FP32)
- No instruction-tuning data format yet
