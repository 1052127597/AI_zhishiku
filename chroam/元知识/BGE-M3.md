---
topic: BGE-M3
tags: [BGE-M3, 向量模型]
---

## 是什么

### 定义
BGE-M3 的核心功能就是如何把一个文本列表，稳定地转换成一组高质量、可比较的向量列表。

## 怎么做

### BGE-M3模型选择
BGE-M3 主要有三种调用方式，对你“从零搭建、每层可控”的路线，首选 sentence-transformers，它最通用、代码最短，也方便你后续替换其他嵌入模型。
其他两种：
FlagEmbedding 是 BGE 的官方库，功能更全，能同时输出稠密、稀疏、多向量三种结果；pymilvus[model] 则是在你用 Milvus 生态时才会用到。起步阶段不必贪多，先把 sentence-transformers 这一条跑通。
### sentence-transformers下载
```bash
pip install sentence-transformers
```
如果下载模型时网络不畅，可以先设 Hugging Face 镜像（Ubuntu 终端里执行）：
```bash
export HF_ENDPOINT=https://hf-mirror.com
```
### BGE-M3模型使用
1.创建文件夹，创建文件，写代码，执行程序。
```bash
mkdir chroam
cd chroam
vim BGM.py
python BGM.py
```
### BGM.py 代码
BGM.py内容：

```python
from sentence_transformers import SentenceTransformer
model = SentenceTransformer("BAAI/bge-m3")
texts = ["深度学习中的注意力机制", "BM25 是一种关键词检索算法", "Ubuntu 22.04 默认 Python 版本是 3.10"]
vectors = model.encode(texts)
print(vectors.shape)
```
输出会是 (3, 1024)，意思是 3 条文本，每条被转换成了一个 1024 维的稠密向量。这就是你要喂给 Chroma 的 embeddings 参数。
### normalize_embeddings 参数
```python
vectors = model.encode(texts, normalize_embeddings=True)
```
BGE-M3 的稠密向量默认是对 [CLS] token 的隐藏状态做 L2 归一化后的结果。显式开启归一化，能保证你用余弦相似度比较向量时数值稳定，这也是 Chroma 等向量库做相似度计算时的常见预期。
### device 参数
```python
model = SentenceTransformer("BAAI/bge-m3", device="cpu")   # 纯 CPU
# 或者 device="cuda" 如果有 N 卡
```
