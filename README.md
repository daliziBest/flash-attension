# Attention

For bs=4, num_heads=8, len_query=4096, len_kv = 8192.      RTX 5090 @ 400W, compile with CUDA 13.0
- Theoretical limit: 209.5 TFLOPS(https://forums.developer.nvidia.com/t/rtx-5090-peak-bf16-tensor-tflops/350543)


| Kernel           |   Latency (ms) |   TFLOPS |   % SOL |
|:-----------------|---------------:|---------:|--------:|
| F.sdpa() - FA    |         3.2959 |   166.8  |   79.62 |
| F.sdpa() - CuDNN |         3.006  |   182.88 |   87.3  |
| flash-attn       |         3.2266 |   170.38 |   81.33 |
