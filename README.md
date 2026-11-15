# Ferrum

CPU Llama inference in Rust. No PyTorch and no llama.cpp at runtime.

Ferrum loads a GGUF file, tokenizes with the model's SentencePiece vocabulary, and runs a scalar or AVX2+FMA forward pass whose logits are checked against llama.cpp. The HTTP server is still a mock: `ferrum serve --mock` speaks the OpenAI completions API without running the model, and `ferrum serve` without `--mock` exits.

## Crates

| Crate | What it does |
| --- | --- |
| `core-types` | Shared types: dtypes, model and kernel traits, the KV cache, the scheduler, and the OpenAI completion API |
| `gguf` | Memory-mapped reader for little-endian GGUF v2 and v3 |
| `kernels` | Scalar reference and AVX2+FMA math for the forward pass |
| `tokenizer` | SentencePiece encoder and decoder loaded from GGUF metadata |
| `model` | Llama forward pass over GGUF weights and a pre-allocated KV cache |
| `kvcache` | Pre-allocated f32 key/value slots for attention |
| `scheduler` | Greedy continuous batcher for prefill and decode |
| `server` | Mock OpenAI-compatible HTTP API (actix-web) |
| `ferrum-cli` | The `ferrum` binary |

## Build and test

```bash
cargo build --release
cargo test --workspace
cargo run --release -p ferrum-cli -- serve --mock
```

Acceptance tests that need a GGUF file and a pinned llama.cpp build are marked `#[ignore]`. See [docs/STATUS.md](docs/STATUS.md) for measured results and [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) for the design.

## Design rules

- Rust 2021, stable toolchain. Kernel parallelism is rayon.
- Inference runs on dedicated OS threads, never on the async runtime.
- `unsafe` is allowed only in `crates/kernels` and the mmap layer of `crates/gguf`, and every block has a `// SAFETY:` comment stating its invariant.
- Primary model: TinyLlama-1.1B-Chat. Compute formats: F32, F16, Q8_0.

## Results

| Check | Result |
| --- | --- |
| Tokenizer | 200-line corpus, 0 mismatches against `llama-tokenize` |
| Q8_0 logits | 5 prompts × 129 tokens, top-1 agreement ≥ 0.99 with llama.cpp |
| F16 logits | max abs error ≤ 0.1, top-1 agreement ≥ 0.99 |
| GGUF fuzzing | 29,775 runs, 0 panics |

## License

MIT. See [LICENSE](LICENSE).
