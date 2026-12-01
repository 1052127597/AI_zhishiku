from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
import chromadb
import torch

# 1. 你的原始文本（实际中来自 PDF/Markdown 解析）
raw_text = """注意力机制的核心是让模型在处理每个位置时，能够关注输入序列中所有位置的信息。
它通过计算查询向量与键向量的相似度得到权重，再用这些权重对值向量加权求和。
BM25 是一种基于词频和逆文档频率的关键词检索算法，擅长精确匹配专有名词。"""
# 2. 切分成 chunks —— 这里手动按句号切，实际中你用自己的切分函数
chunks = [s.strip() for s in raw_text.split("。") if s.strip()]
# chunks = ["注意力机制的核心是...", "它通过计算查询向量...", "BM25 是一种..."]
# 3. 用 BGE-M3 编码成 vectors
embed_model = SentenceTransformer("BAAI/bge-m3",local_files_only=True)
vectors = embed_model.encode(chunks, normalize_embeddings=True).tolist()
# 4. 存入 Chroma
# 用 upsert 代替 add：已存在的 id 会更新，不存在的会插入，脚本可以反复运行
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_or_create_collection(name="learning_notes")
collection.upsert(
    documents=chunks,
    embeddings=vectors,
    ids=[f"chunk_{i}" for i in range(len(chunks))]
)
# 5.查询
question = "BM25是什么？"
query_vector = embed_model.encode([question], normalize_embeddings=True).tolist()
results = collection.query(query_embeddings=query_vector, n_results=5)
# print(results)

# 6.加载语言模型。
print("加载语言模型...")
model_path = "./dir"
tokenizer = AutoTokenizer.from_pretrained(model_path, trust_remote_code=True)
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token

bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_use_double_quant=True,
    bnb_4bit_compute_dtype=torch.float16
)
model = AutoModelForCausalLM.from_pretrained(
    model_path,
    quantization_config=bnb_config,
    device_map="auto",
    trust_remote_code=True
)
model.eval()

# 7. 把检索到的资料和问题拼成 prompt，交给语言模型生成答案
contexts = results["documents"][0]  # List[str]，按距离升序
context_text = "\n\n".join(f"[资料{i+1}] {c}" for i, c in enumerate(contexts))

prompt = f"""请只根据下面提供的资料回答问题。如果资料中没有答案，就回答“资料中没有相关信息”，不要编造。

{context_text}

问题：{question}
答案："""

# 如果 tokenizer 自带 chat_template（指令微调模型通常有），优先用它
if getattr(tokenizer, "chat_template", None):
    messages = [{"role": "user", "content": prompt}]
    input_text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
else:
    input_text = prompt

inputs = tokenizer(input_text, return_tensors="pt").to(model.device)

with torch.no_grad():
    output_ids = model.generate(
        **inputs,
        max_new_tokens=256,
        do_sample=False,          # 贪心解码，先保证答案稳定
        repetition_penalty=1.05,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )

# 只解码新生成的部分，跳过输入 prompt
new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
answer = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()

# 8. 打印检索资料和答案，方便定位问题
print("\n===== 检索到的资料（按距离升序）=====")
for i, c in enumerate(contexts):
    print(f"[{i+1}] distance={results['distances'][0][i]:.4f}  {c}")

print("\n===== 模型回答 =====")
print(answer)
