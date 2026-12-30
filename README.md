# GPT from Scratch

A character-level language model built from scratch in PyTorch, following Andrej Karpathy's [Let's build GPT: from scratch, in code, spelled out](https://www.youtube.com/watch?v=kCc8FmEb1nY).

I built this project to understand what happens under the hood when GPT predicts the next token. It starts with a simple bigram language model and progresses to a decoder-only Transformer with **212,545 trainable parameters**.

Both models are designed to learn from [Tiny Shakespeare](https://github.com/karpathy/char-rnn/tree/master/data/tinyshakespeare), a dataset containing approximately 1.1 million characters and 65 unique tokens.

## Architecture

The implementation is based on the Transformer architecture introduced by Vaswani et al. in [Attention Is All You Need (2017)](https://arxiv.org/abs/1706.03762).

![Original Transformer architecture](./transformer.jpg)

*Figure 1 — The original Transformer architecture. This project implements a decoder-only variant, omitting the encoder and cross-attention layers.*

The model consists of four Transformer blocks, each containing multi-head causal self-attention, a feed-forward network, residual connections and layer normalization.

### What each part does

| Term | Role in this model |
| --- | --- |
| Token embedding | Gives each character a learned vector of numbers. |
| Positional embedding | Adds information about where the character appears in the sequence. |
| Self-attention | Lets each position gather information from other positions in the same sequence, including itself. |
| Queries, keys and values | A query describes what a position is looking for. Matching it against keys determines how much of each value to include. |
| Causal mask | Hides future characters. When predicting the next character after `hel`, the model can't see the rest of `hello`. |
| Multi-head attention | Runs several attention calculations in parallel so each head can learn a different pattern of relationships. |
| Feed-forward network (FFN) | Processes the features gathered at each position, using the same network for every position. |
| Residual connection | Adds a layer's output to its input so the layer can refine the existing representation. |
| Layer normalization | Normalizes the features at each position to help stabilize training. |
| Language modeling head | Converts each position's final representation into 65 scores (logits), one per possible next character. |
| Softmax | Turns scores into weights that sum to one. It produces attention weights inside the model and next-character probabilities during generation. |

### Model configuration

| Hyperparameter | Value |
| --- | ---: |
| Vocabulary size | 65 |
| Context length | 64 |
| Embedding dimension | 64 |
| Attention heads | 4 |
| Head dimension | 16 |
| Transformer blocks | 4 |
| Feed-forward dimension | 256 |
| Batch size | 32 |
| Dropout | 0.2 |
| Learning rate | 0.0003 |
| Training iterations | 5,000 |
| Optimizer | AdamW |

### Parameter distribution

| Component | Parameters |
| --- | ---: |
| Token embeddings | 4,160 |
| Positional embeddings | 4,096 |
| Multi-head attention | 66,560 |
| Feed-forward networks | 132,352 |
| Layer normalization | 1,152 |
| Language modeling head | 4,225 |
| **Total** | **212,545** |

The feed-forward networks account for approximately 62% of the model's trainable parameters.

## Implementation highlights

- **Character-level tokenization** — Builds a vocabulary directly from the dataset and maps each unique character to an integer ID.
- **Learned embeddings** — Uses [PyTorch's Embedding](https://docs.pytorch.org/docs/stable/generated/torch.nn.Embedding.html) to represent token identities and positions within a sequence.
- **Causal self-attention** — Implements scaled dot-product attention using matrix multiplication, a lower triangular mask and [Softmax](https://docs.pytorch.org/docs/stable/generated/torch.nn.functional.softmax.html).
- **Multi-head attention** — Uses independent attention heads registered through [ModuleList](https://docs.pytorch.org/docs/stable/generated/torch.nn.ModuleList.html), concatenating their outputs before a linear projection.
- **Feed-forward networks** — Expands each token's representation from 64 to 256 dimensions, applies ReLU and projects it back to the original embedding dimension.
- **Residual connections and pre-normalization** — Applies [LayerNorm](https://docs.pytorch.org/docs/stable/generated/torch.nn.LayerNorm.html) before each sublayer and adds its output back to the input.
- **Autoregressive generation** — Samples the next character using [torch.multinomial](https://docs.pytorch.org/docs/stable/generated/torch.multinomial.html) and maintains a sliding context window during generation.
- **Training and validation** — Uses mini-batch training, cross-entropy loss, dropout and the [AdamW optimizer](https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html).

## Technologies

| Technology | Purpose |
| --- | --- |
| [Python](https://www.python.org/) | Model implementation and data processing |
| [PyTorch](https://pytorch.org/) | Tensor operations, neural network layers and automatic differentiation |
| [Jupyter Notebook](https://jupyter.org/) | Interactive experiments and mathematical exploration |
| [CUDA](https://developer.nvidia.com/cuda-zone) | Optional GPU acceleration |

The implementation builds the attention mechanism and Transformer blocks directly from PyTorch primitives. No pretrained weights or high-level Transformer libraries are required.

## Project structure

```text
gpt-from-scratch/
├── data/
├── notebooks/
├── .gitignore
├── bigram.py
├── gpt.py
├── transformer.jpg
└── README.md
```

- [data/](data/) — Tiny Shakespeare dataset.
- [notebooks/](notebooks/) — Development notebook covering tokenization, batching, embeddings and the mathematical intuition behind self-attention.
- [bigram.py](bigram.py) — Baseline language model that predicts the next character using only the current one.
- [gpt.py](gpt.py) — GPT implementation, training loop, evaluation and text generation.
- [transformer.jpg](transformer.jpg) — Original Transformer architecture diagram.

## Limitations

- **Dataset size** — Training data is limited to Shakespeare's works, restricting the diversity of language patterns the model can learn.
- **Tokenization** — Character-level tokenization requires longer sequences to represent text compared to common subword tokenization methods.
- **Context length** — The model can only access the previous 64 characters during generation.
- **Model capacity** — Approximately 213K parameters limit the complexity of patterns the model can represent.
- **Inference efficiency** — Generation recomputes attention over the context window for every new token.
- **Checkpointing** — Training progress and model weights are currently stored only in memory.
- **Evaluation** — Training and validation use different portions of the same dataset. Full training results and benchmarks have yet to be documented.

<!-- ## Potential improvements

- [ ] Implement Byte Pair Encoding (BPE).
- [ ] Add model checkpointing and training resumption.
- [ ] Implement temperature, top-k and top-p sampling.
- [ ] Add learning rate scheduling and gradient clipping.
- [ ] Implement KV caching for autoregressive generation.
- [ ] Experiment with RoPE, RMSNorm and SwiGLU.
- [ ] Compare architectural changes through ablation studies.
- [ ] Track training loss, validation loss and perplexity across experiments. -->

## References

- Vaswani et al. (2017). [Attention Is All You Need](https://arxiv.org/abs/1706.03762)
- Andrej Karpathy. [Let's build GPT: from scratch, in code, spelled out](https://www.youtube.com/watch?v=kCc8FmEb1nY)
- Andrej Karpathy. [Neural Networks: Zero to Hero](https://github.com/karpathy/nn-zero-to-hero)
- Andrej Karpathy. [nanoGPT](https://github.com/karpathy/nanoGPT)
- [PyTorch documentation](https://docs.pytorch.org/docs/stable/index.html)
