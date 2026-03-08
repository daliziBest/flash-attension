# Attention

## 测试条件

For bs=4, num\_heads=8, len\_query=4096, len\_kv = 8192.      RTX 5090 @ 400W, compile with CUDA 13.0

- Theoretical limit: 209.5 TFLOPS(<https://forums.developer.nvidia.com/t/rtx-5090-peak-bf16-tensor-tflops/350543>)

## 测试结果(v1-v2均经过auto_tune)

| Kernel           |   Latency (ms) |   TFLOPS |   % SOL |
|:-----------------|---------------:|---------:|--------:|
| F.sdpa() - FA    |         3.2932 |   166.94 |   79.68 |
| F.sdpa() - CuDNN |         3.0034 |   183.04 |   87.37 |
| flash-attn       |         3.2251 |   170.46 |   81.37 |
| v1               |         4.1227 |   133.35 |   63.65 |
| v2               |         3.2082 |   171.36 |   81.79 |



## benchmark

`python main.py`

## profile

`sudo $(which ncu) --set full --import-source yes -f -o v1 ../myenv/bin/python  main.py --profile 1`

## version1

### flash\_attn2算法

![flash\_attn2算法](fa2.png)

### 整体代码结构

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

### tiling 方案图示

![tiling 方案图示](tile.png)

## version2

### 解决方案参考

- [Tensor Core MMA Swizzle Layout](https://yang-yifan.github.io/blogs/mma_swizzle/mma_swizzle.html)

### bank conflict 图示
![bank conflict 图示](bank_conflict.png)

## version3
