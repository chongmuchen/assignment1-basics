# 用相同训练设置比较 OpenWebText 和 TinyStories

沿用第 7.2 节 TinyStories 学习率实验中选出的检查点配置，保持 2 层、4 头、隐藏宽度 64、前馈宽度 192、上下文 64 和峰值学习率 0.01。每次运行取 8 段为一批，更新 60 次，共 30,720 个训练 token，分别用各自的验证集评估。设备为 Apple M4 Pro 的 MPS。

| 数据与词表 | 验证损失（nats/token） |
|---|---:|
| TinyStories，10,000 项 | 5.266 |
| OpenWebText，32,000 项 | 7.835 |

Web 文本包含更多主题和格式，而两个分词器对相同字节也可能切出不同数量的 token。这里观察到的是两个模型在各自预测任务上的损失差距，数值同时受到语料分布、分词和词表大小影响。[两条验证曲线](corpora.svg) · [末次测量](results.json)

用 “The new” 作提示，按温度 0.8、top-p 0.9 生成至多 256 个新 token。模型学到了一些网页文本的表面特征，例如空行、大写词和标点，但频繁换行，句子之间缺少连贯关系。与 TinyStories 相比，同样的短训练预算在主题和格式更加多样的文本上分散到了更多模式。[原始生成文本](sample.txt)

```sh
.venv/bin/python -m cs336_basics.openwebtext data data/runs/repeat-7.4 reports/repeat-7.4 data/runs/7.2/lr-0.01
```
