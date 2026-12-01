---
topic: Chroma
tags: [BGE-M3, Chroma, 向量模型, 向量数据库]
---

## 怎么做

### BGE-M3模型加载Chroma使用
完整代码：`/home/yaoguai/chroam/代码块/BGM_Chroma.py`

关键步骤（省略了 `raw_text` 定义和 BGE-M3 加载，完整版见上面路径）：
```python
#加载chroma库
import chromadb
# 1. 你的原始文本（实际中来自 PDF/Markdown 解析）
# 2. 切分成 chunks —— 这里手动按句号切，实际中你用自己的切分函数
chunks = [s.strip() for s in raw_text.split("。") if s.strip()]
# 3. 用 BGE-M3 编码成 vectors
# 4. 存入 Chroma
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_or_create_collection(name="learning_notes")
collection.add(
    documents=chunks,
    embeddings=vectors,
    ids=[f"chunk_{i}" for i in range(len(chunks))]
)
# 5.查询
query_vector = model.encode(["BM25是什么？"], normalize_embeddings=True).tolist()
results = collection.query(query_embeddings=query_vector, n_results=5)
print(results)
```
