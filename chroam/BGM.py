from sentence_transformers import SentenceTransformer

model = SentenceTransformer("BAAI/bge-m3")

texts = ["深度学习中的注意力机制", "BM25 是一种关键词检索算法", "Ubuntu 22.04 默认 Python 版本是 3.10"]
vectors = model.encode(texts)

print(vectors.shape)
