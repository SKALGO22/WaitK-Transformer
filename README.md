# WaitK-Transformer

## Executive Summary
Simultaneous autoregressive translation faces a fundamental latency-accuracy tradeoff. By implementing a wait-$k$ causal intervention, the model introduces a deterministic latency delay that enables streaming generation without waiting for the full source sequence to conclude. This prevents the $O(T^2)$ time complexity on generation, bounding it to an acceptable latency profile.

## Architecture ASCII Diagram
```text
[Asynchronous READ Buffer]
           | (Chunk of k tokens)
           v
[MultiStreamEmbedding]
   | (Audio, Text -> Unified D)
   v
[WaitKAttentionMask] <---+ (Restricts future visibility)
   |                     |
   v                     v
[Asynchronous Loop] --> [KVCache]
   | (Update persistent keys/values)
   v
[WRITE Emitter] (1 token at a time)
```

## Tensor Mechanics & Dimension Tracking
Explicit tracking of the shape of every tensor at each transformation stage in the attention block:

- **Input X**: `(Batch, Time, Channels)`
- **Q, K, V Proj**: `(Batch, Time, n_head * head_dim)` -> Reshaped: `(Batch, n_head, Time, head_dim)`
- **Attention Score**: `Q @ K.T` -> `(Batch, n_head, Time, Time)`
- **Mask Applied**: `Score.masked_fill_(Mask == 0, -inf)` -> `Softmax` -> `Attention Weights`
- **Output Context**: `Weights @ V` -> `(Batch, n_head, Time, head_dim)` -> Reshaped: `(Batch, Time, Channels)`

## Execution Commands
To build the environment and run adversarial validation:

```bash
# Setup
python -m venv venv
source venv/bin/activate # or venv\Scripts\activate on Windows
pip install torch

# Run Unit Tests
python -m unittest discover tests/
```
