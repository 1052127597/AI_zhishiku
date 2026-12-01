---
topic: Chroma
tags: [Chroma, 向量数据库]
---

## 是什么

### 词源
Chroma 美[ˈkroʊmə] 色彩饱和度。
色彩饱和度介绍：饱和度越高，颜色越鲜艳浓郁；饱和度越低，颜色越灰暗清淡。

### 定义
Chroma 是一个开箱即用的 AI 原生向量数据库，围绕"让你能持续管理和使用知识"来设计。
它拥有这些能力：
持久化：数据自动保存到本地的 SQLite 文件，程序重启后知识不会丢失。
元数据过滤：支持在查询时直接按来源、标签等条件筛选结果。
增删改管理：提供了完整的数据操作接口，而不是像 FAISS 那样需要自己绕路实现。
混合检索：原生支持稠密向量、稀疏向量和全文/正则搜索的结合。

## 怎么做

### 1. 创建并激活虚拟环境
```bash
python3 -m venv chroma-env
source chroma-env/bin/activate
```
### 2. 安装 Chroma 客户端
```bash
pip install chromadb
```
### 3. 如何验证安装成功
安装完成后，可以在终端里快速验证一下。
```bash
python -c "import chromadb; print(f'Chroma version: {chromadb.__version__}')"
```
如果成功输出版本号，就说明安装好了。
如下：
```bash
(chroma-env) yaoguai@yaoguai-System-Product-Name:~$ python -c "import chromadb; print(f'Chroma version: {chromadb.__version__}')"
Chroma version: 1.5.9
```

