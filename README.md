# Attention

## 测试条件
For bs=4, num_heads=8, len_query=4096, len_kv = 8192.      RTX 5090 @ 400W, compile with CUDA 13.0
- Theoretical limit: 209.5 TFLOPS(https://forums.developer.nvidia.com/t/rtx-5090-peak-bf16-tensor-tflops/350543)

## 测试结果
| Kernel           |   Latency (ms) |   TFLOPS |   % SOL |
|:-----------------|---------------:|---------:|--------:|
| F.sdpa() - FA    |         3.2959 |   166.8  |   79.62 |
| F.sdpa() - CuDNN |         3.006  |   182.88 |   87.3  |
| flash-attn       |         3.2266 |   170.38 |   81.33 |
| v1               |         4.2732 |   128.65 |   61.41 |

## flash_attn2算法
![flash_attn2算法](fa2.png)

## 整体代码结构
```
// 参数准备
// load Q from gmem to smem
// move Q from smem to register
for kv_block
  // load K from gmem to smem
  // move K from smem to register
  // QK mma
  // 规约计算rowmax，更新m
  // rescale O
  // 更新S,S数据迁移到P
  // 规约计算rowsum，更新l
  // load V from gmem to smem
  // move V from smem to register
  // PV mma, 累加到O
// write O to gmem
```

## tiling 方案图示
![tiling 方案图示](tile.png)