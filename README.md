# mini-llm-lab: a GPT from scratch, measured against the true entropy of its data

Language-model experiments usually report a loss with nothing to compare it to: is 3.2 nats good? This project trains a small modern GPT on a **synthetic language whose probability law is known exactly**, so every number has a floor. It answers:

- how close can a model get to the best possible loss?
- what do scaling, position encodings, tokenizers and fine-tuning really buy?

Everything is written from scratch in PyTorch and numpy:

| Component | What is implemented |
|---|---|
| **Data** | A hidden Markov model with state = (*topic*, *syntactic class*). The topic is sticky, so predicting well needs **long context**; a small grammar orders determiners, adjectives, nouns, verbs and so on. The vocabulary is 2,548 pronounceable pseudo-words. **The exact log-likelihood of any document comes from the forward algorithm**, which gives the Bayes-optimal loss. |
| **Tokenizer** | Byte-pair encoding with GPT-2-style pre-tokenisation and incremental merge updates, plus a vectorised batch encoder that is tested against the reference encoder. |
| **Model** | Decoder-only transformer: RMSNorm, **rotary position embeddings**, SwiGLU, weight tying, scaled residual initialisation, **KV cache**, and swappable position encodings (RoPE, learned or none). |
| **Training** | AdamW, warm-up + cosine schedule, bf16 autocast, gradient clipping. Fresh data is sampled every step, as in scaling-law studies. |
| **Fine-tuning** | **LoRA** adapters (trainable A and B, frozen W, B initialised to zero so training starts from the base model). |
| **Baseline** | An interpolated Kneser-Ney-style word trigram (absolute discounting with a continuation-count unigram). |

All losses are in **nats per word**, which makes them comparable across tokenizers and with the HMM's exact likelihood.

![Benchmark](docs/benchmark.png)

## 1. Scaling: how close to the floor?

Six models (0.02M to 14M non-embedding parameters) were each trained on 40M fresh tokens:

| Model | Parameters | Test loss | Gap to Bayes-optimal |
|---|---|---|---|
| unigram (word frequencies only) | – | 6.043 | 1.744 |
| Kneser-Ney trigram | – | 5.199 | 0.900 |
| xs | 0.02M | 5.082 | 0.783 |
| s | 0.11M | 4.441 | 0.142 |
| m | 0.64M | 4.347 | 0.048 |
| l | 1.77M | 4.333 | 0.034 |
| xl | 4.82M | 4.327 | 0.028 |
| **xxl** | **14.2M** | **4.323** | **0.024** |
| **Bayes-optimal (exact)** | – | **4.299** | 0 |

- **The largest model closes 98.6% of the gap between a unigram model and the true entropy.** The trigram closes 48%.
- **The power-law fit L(N) = E + A·N^(−α) estimates the irreducible loss at E = 4.325, about 0.026 nats above the true floor of 4.299.** The rest of the gap is data, not parameters: the 14M model's learning curve was still falling at 40M tokens (4.335 at 31M, 4.323 at 40M). This is exactly why scaling-law fits on fixed token budgets overestimate the irreducible loss, and with a known floor it can be measured instead of guessed.
- **Per-position loss** (top right in the figure): the trigram stays flat around 5.2 nats. The GPT tracks the Bayes curve word by word: it is high on the first word and drops as the topic becomes identifiable from context. In other words, it does what the forward algorithm does.

## 2. Position encodings and length extrapolation

The same 0.64M model was trained for 20M tokens on 128-word documents, then evaluated on 256-word documents:

| Position encoding | Loss, trained lengths | Loss, words 1–128 | Loss, words 129–256 (never seen) |
|---|---|---|---|
| **RoPE** | **4.376** | **4.370** | **5.35** |
| none (NoPE, causal mask only) | 4.530 | 4.524 | 6.27 |
| learned absolute | 4.621 | 4.614 | 7.60 |
| Bayes-optimal | | 4.294 | 4.272 |

**RoPE is best in-distribution and degrades least beyond the training length, but no variant extrapolates.** Every model loses about 1 nat (RoPE) or much more past word 128, while the Bayes loss keeps *falling*, since there is more context. Learned absolute embeddings fail almost immediately: positions past the training range are untrained vectors. NoPE is sometimes reported to extrapolate better; it did not here.

## 3. Tokenizer vocabulary

The same model was trained on the **same number of words** for every BPE vocabulary size:

| Vocabulary | Tokens per word | Test loss | Training time |
|---|---|---|---|
| 64 | 3.99 | 4.460 | 135 s |
| 256 | 2.39 | 4.414 | 77 s |
| 1,024 | 1.69 | 4.376 | 85 s |
| 3,072 | 1.18 | **4.345** | **59 s** |

Bigger vocabularies win twice. Each word costs fewer tokens, so the model sees more context per position, and training is cheaper. The caveat is specific to this language: it has only 2,548 distinct words, so a 3k vocabulary is almost word-level. On open-vocabulary text, very large vocabularies leave rare tokens undertrained and inflate the embedding table.

## 4. Fine-tuning under domain shift: LoRA vs full fine-tuning

The 4.8M model was pre-trained on domain A. Domain B has the same words and grammar but **16 new topics**, and the fine-tuning set is only 200k words, revisited for 6 epochs:

| Method | Trainable parameters | Domain-B loss (target) | Domain-A loss (forgetting) |
|---|---|---|---|
| no fine-tuning | 0 | 6.224 | 4.327 |
| LoRA r = 1 | 29,568 | 5.252 | 5.210 |
| LoRA r = 4 | 118,272 | 5.066 | 5.354 |
| **LoRA r = 16** | **473,088** | **4.871** | 5.323 |
| last block only | 803,328 | 5.171 | 5.051 |
| full fine-tuning | 5,082,368 | **4.751** | 5.589 |
| Bayes-optimal (B) | | 4.382 | |

- **LoRA r = 16 recovers 92% of full fine-tuning's improvement with 9% of the trainable parameters, and forgets less** (domain A: 5.32 vs 5.59).
- Rank matters: each 4× increase in rank buys about 0.2 nats here.
- Tuning only the last block forgets least, but learns less than LoRA with fewer parameters.
- No method gets near domain B's floor (4.38). 200k words is not enough to relearn 16 topics' word preferences.

## 5. KV cache

Generation with a batch of 8 on the 4.8M model (RTX 4050 laptop GPU):

| New tokens | With cache | Without cache | Speed-up |
|---|---|---|---|
| 64 | 1.00 s | 0.96 s | 1.0× |
| 128 | 1.96 s | 1.83 s | 0.9× |
| 256 | 3.08 s | 5.21 s | 1.7× |
| 448 | 6.64 s | 18.23 s | **2.7×** |

The cache turns generation from O(n²) to O(n) work, but **it only pays off once sequences are long enough for compute to matter**. At this model size, each decoding step on a laptop GPU is dominated by kernel-launch overhead, which is the same with or without the cache. The tests verify that cached and uncached greedy decoding produce identical tokens for all three position encodings.

## Quick start

```bash
pip install -e ".[dev]"
minillm all --out outputs          # every experiment + figure (~70 min on a laptop GPU)
minillm scaling --sizes s,m,l --tokens 20e6
minillm sample --size m            # train a small model and print generated text
pytest                             # 13 tests
```

The tests check:

- **the forward algorithm against brute-force enumeration over all hidden paths**, and the sampler against known marginals,
- BPE merges, round-trips, and that the vectorised encoder equals the reference encoder,
- **causality** (changing future tokens never changes past logits) and **KV-cache exactness** for every position encoding,
- RoPE scores depend only on relative position,
- LoRA starts exactly at the base model, trains only the adapters, and its merged weight equals the adapter path,
- Kneser-Ney probabilities sum to 1, and the power-law fit recovers known parameters,
- a short CPU training run learns, and the CLI runs end to end.

What the data looks like (one document from the HMM):

> stais shubros rokair rotgo gut founsotkain ba santeatvai vot klet ste chekle shubros featbrotsea sut gut bor plait kaissoudroun …

## Layout

```
src/minillm/
  data.py         HMM language: vocabulary, topic x grammar states, vectorised sampler, exact forward algorithm
  tokenizer.py    BPE training / encoding, vectorised batch encoder
  model.py        GPT (RMSNorm, RoPE, SwiGLU, KV cache), LoRA
  ngram.py        Kneser-Ney-style trigram baseline
  train.py        streaming corpus, training loop, per-word evaluation
  experiments.py  scaling, positions, tokenizer, fine-tuning, KV cache
  cli.py          `minillm all | scaling | sample`, figure
docs/             figure + results.json from the reference run
```

## License

MIT
