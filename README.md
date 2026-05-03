# Attention

## 测试条件

For bs=4, num\_heads=8, len\_query=4096, len\_kv = 8192.      RTX 5090 @ 400W, compile with CUDA 13.0

- Theoretical limit: 209.5 TFLOPS(<https://forums.developer.nvidia.com/t/rtx-5090-peak-bf16-tensor-tflops/350543>)

## 测试结果(v1-v2均经过auto_tune)

| Kernel           |   Latency (ms) |   TFLOPS |   % SOL |
|:-----------------|---------------:|---------:|--------:|
| F.sdpa() - FA    |         3.2937 |   166.91 |   79.67 |
| F.sdpa() - CuDNN |         3.0034 |   183.04 |   87.37 |
| flash-attn       |         3.2297 |   170.22 |   81.25 |
| v1               |         4.1216 |   133.38 |   63.67 |
| v2               |         3.2082 |   171.36 |   81.79 |
| v3 (1-way)       |         3.046  |   180.49 |   86.15 |
| v3 (2-way)       |         3.1447 |   174.82 |   83.45 |
| v4               |         2.9757 |   184.75 |   88.18 |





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
overlap load and computation
### 解决方案记录

- [overlap随笔](https://zhuanlan.zhihu.com/p/2034623570911958738)

### 1-way prefetch in flight  核心代码结构
```
load_K(0)
for i in Iter_Count
   wait_group 0
   __syncthreads()
   load_V(i)
   // computation K, 1-way prefetch in flight
   ....


   wait_group 0
   __syncthreads()
   load_K(i + 1)
   // computation V, 1-way prefetch in flight
```
### 2-way prefetch in flight  核心代码结构
```
load_K(0)
load_V(0)
for i in Iter_Count
   wait_group 1
   __syncthreads()
   load_K(i + 1)
   // computation K, 2-way prefetch in flight
   ....


   wait_group 1
   __syncthreads()
   load_V(i + 1)
   // computation V, 2-way prefetch in flight
```
## version4
ldmatrix k and v   x2->x4