# 7.3 Transformer 消融实验

在本机 Apple Silicon MPS 上使用官方 TinyStories 训练与验证分词数组。模型有 2 层、4 个注意力头、隐藏维度 64、上下文长度 64。每次用 seed 42、批量大小 8 训练 60 步，共处理 30,720 个训练 token；验证各取 4 个批次并复用同一组采样窗口。学习率 0.01 来自 [7.2 的短程扫描](../7.2/README.md)，调度从 5 步预热转入余弦衰减，末端学习率为峰值的十分之一。

| 变体 | 峰值学习率 | 第 60 步验证损失（nats/token） | 学习曲线 |
| --- | ---: | ---: | --- |
| Pre-norm、RoPE、SwiGLU 基线 | 0.01 | 5.2661 | 各图均含基线 |
| 移除全部 RMSNorm | 0.01 | 4.7880 | [RMSNorm 与学习率](rmsnorm.svg) |
| 移除全部 RMSNorm | 0.003 | 5.1737 | |
| 移除全部 RMSNorm | 0.001 | 5.8185 | |
| Post-norm | 0.01 | 5.9273 | [Pre-norm 与 post-norm](post-norm.svg) |
| NoPE | 0.01 | 5.2616 | [RoPE 与 NoPE](nope.svg) |
| 无门控 SiLU | 0.01 | 5.3571 | [SwiGLU 与 SiLU](swiglu-silu.svg) |

- **RMSNorm**。移除每层两个 RMSNorm 和最终 RMSNorm 后，原学习率仍跑完 60 步、各验证点的损失均为有限值，且在三档学习率里收尾最好。降低学习率同样能跑完，但损失下降更慢。这个现象对应两层模型、单个种子和固定的梯度裁剪条件。
- **Post-norm**。归一化移到每条残差连接之后，最后一块已归一化，省去额外输出 RMSNorm。验证损失在相同学习率下高 0.6612。
- **NoPE**。去掉对 Q、K 的旋转位置编码并保留因果掩码。验证损失仅差约 0.0045，这次短程测量难以分出两者。
- **SiLU**。无门控 SiLU 的中间维度设为 256（4 × hidden size），SwiGLU 为 192。SiLU 版全模型少 8,192 个参数（约 0.6%），末步损失高 0.0909。

[原始末步指标](results.json)与图例名称对应。曲线中的墙钟时间来自单次本地运行，包含训练与验证过程中的设备启动开销。

```bash
.venv/bin/python -m cs336_basics.ablations data data/runs/7.3-repro experiments/7.3-repro \
  --lr 0.01 --profile short --device mps
```
