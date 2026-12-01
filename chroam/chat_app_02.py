import gradio as gr
import chromadb
import torch
import uuid
from datetime import datetime
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

# ============ 全局：启动时只加载一次 ============
#加载语句转换向量模型
print("加载 BGE-M3...")
embed_model = SentenceTransformer("BAAI/bge-m3", local_files_only=True)
#加载本地向量库
print("连接 Chroma...")
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_or_create_collection(name="learning_notes")
#加载文字转向量，向量转文字模型，并进行量化。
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
print("全部加载完成。")


# ============ 工具函数 ============
#history 是 [{"role": "user"/"assistant", "content": "..."}] 格式
#Gradio 6 的 content 可能是 str 或内容块列表，统一成纯文本
def normalize_content(content):
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, dict) and block.get("type") == "text":
                parts.append(block.get("text", ""))
            elif isinstance(block, str):
                parts.append(block)
        return "".join(parts)
    return str(content)

#原始知识切分规则。
def split_text(text, chunk_size=400):
    """按段落切；段落太长再按句号切。返回 chunk 列表。"""
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks = []
    for para in paragraphs:
        if len(para) <= chunk_size:
            chunks.append(para)
        else:
            sentences = para.replace("！", "。").replace("？", "。").split("。")
            current = ""
            for s in sentences:
                s = s.strip()
                if not s:
                    continue
                s = s + "。"
                if len(current) + len(s) <= chunk_size:
                    current += s
                else:
                    if current:
                        chunks.append(current)
                    current = s
            if current:
                chunks.append(current)
    return chunks if chunks else [text]

#模型将问题进行文本回答。
def generate_answer(messages):
    """messages: List[dict]，返回模型生成的纯文本答案"""
    # 第一段：渲染 —— 列表 → 字符串
    if getattr(tokenizer, "chat_template", None):
        input_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    else:
        lines = [f"{m['role']}: {m['content']}" for m in messages]
        input_text = "\n".join(lines) + "\nassistant:"

    # 第二段：分词 —— 字符串 → token id
    inputs = tokenizer(input_text, return_tensors="pt").to(model.device)

    # 第三段：张量送进模型
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=512,
            do_sample=False,
            repetition_penalty=1.05,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
    answer = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    return answer if answer else "（模型没有生成内容）"


# ============ 对话：检索知识库 + 生成对话 ============
def chat_fn(message, history, category_filter):
#如果问题为空时，返回 (清空输入框, 更新后的 history, 检索资料文本)
    if not message.strip():
        return "", history, ""

# 只保留最近 10 条，防止对话太长超出模型上下文窗口，并把 history 里每条消息的 content 规范化成字符串
    normalized_history = []
    for m in history[-10:]:
        normalized_history.append({
            "role": m["role"],
            "content": normalize_content(m["content"])
        })

#问题 → 编码成向量→ 按分类（可选）过滤 + 向量检索 ：5条→ 从 Chroma 的嵌套返回结构里，安全地掏出“文档列表”和“距离列表”→ 交给下一步拼 prompt
    query_vector = embed_model.encode([message], normalize_embeddings=True).tolist()
    if category_filter == "全部":
        results = collection.query(query_embeddings=query_vector, n_results=5)
    else:
        results = collection.query(
            query_embeddings=query_vector,
            n_results=5,
            where={"category": category_filter}
        )

    docs = results.get("documents") or []
    dists = results.get("distances") or []
    contexts = docs[0] if docs and docs[0] else []
    distances = dists[0] if dists and dists[0] else []

    # 3. 拼 prompt：资料 + 问题
    if contexts:
        context_text = "\n\n".join(f"[资料{i+1}] {c}" for i, c in enumerate(contexts))
        prompt = f"""请只根据下面提供的资料回答问题。如果资料中没有答案，就回答“资料中没有相关信息”，不要编造。

{context_text}

问题：{message}
答案："""
    else:
        prompt = f"知识库中没有检索到相关资料。请直接回答：{message}"

    # 4. 生成：历史对话 + 当前（资料+问题）
    messages_for_model = normalized_history + [{"role": "user", "content": prompt}]
#模型将问题进行文本回答。
    answer = generate_answer(messages_for_model)

    # 5. 更新 history：存用户原始问题，不存拼了资料的长 prompt，界面上更干净
    new_history = history + [
        {"role": "user", "content": message},
        {"role": "assistant", "content": answer}
    ]

    # 6. 检索资料展示文本
    if contexts:
        sources_text = "\n\n".join(
            f"[{i+1}] distance={d:.4f}\n{c}"
            for i, (c, d) in enumerate(zip(contexts, distances))
        )
    else:
        sources_text = "（未检索到资料）"

    return "", new_history, sources_text


# ============ 添加知识 ============
def add_knowledge(text, category, source):
    if not text.strip():
        return "请输入内容。"
#原始知识切分规则。
    chunks = split_text(text)
# 用 BGE-M3 编码成 vectors    
    vectors = embed_model.encode(chunks, normalize_embeddings=True).tolist()
#记录知识添加时间
    now = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
#记录知识生成唯一的批次 ID
    batch_id = uuid.uuid4().hex[:8]  # 每批唯一，避免重复添加时覆盖旧数据
    ids = [f"{category}_{batch_id}_{i}" for i in range(len(chunks))]
 
    metadatas = [
        {"category": category, "source": source or "手动输入", "date": now}
        for _ in chunks
    ]
#知识库添加函数
    collection.upsert(
        documents=chunks,
        embeddings=vectors,
        ids=ids,
        metadatas=metadatas
    )
    return f"✅ 已添加 {len(chunks)} 个文本块到「{category}」（来源：{source or '手动输入'}）。"

def preview_delete(category_filter, source_filter):
    """先查出符合条件的记录，展示给用户确认"""
    conditions = []
    if category_filter != "全部":
        conditions.append({"category": category_filter})
    if source_filter.strip():
        conditions.append({"source": source_filter.strip()})
# 长度为 0：没有条件，取全部
    if not conditions:
        targets = collection.get()#collection.get查询知识库向量。
# 长度为 1：直接用这个条件
    elif len(conditions) == 1:
        targets = collection.get(where=conditions[0])
# 长度为 2：用 $and 把两个条件串起来
    else:
        targets = collection.get(where={"$and": conditions})

    if not targets["ids"]:
        return "没有符合条件的记录。", None

    lines = [f"共 {len(targets['ids'])} 条，确认后点「确认删除」：\n"]
    for i, (id_, doc) in enumerate(zip(targets["ids"], targets["documents"])):
        lines.append(f"[{i+1}] {id_}\n{doc[:80]}...\n")
    return "\n".join(lines), targets["ids"]


def confirm_delete(ids_to_delete):
    if not ids_to_delete:
        return "没有可删除的记录。"
    collection.delete(ids=ids_to_delete)
    return f"✅ 已删除 {len(ids_to_delete)} 条记录。"



# ============ GUI ============
with gr.Blocks(title="我的知识库") as demo:
    gr.Markdown("# 📚 个人知识库")

    with gr.Tab("💬 对话"):
        chatbot = gr.Chatbot(label="对话历史", height=450)
        with gr.Row():
            msg_box = gr.Textbox(
                label="问题",
                placeholder="输入你的问题，回车发送...",
                scale=4
            )
            cat_filter = gr.Dropdown(
                choices=["全部", "study", "life"],
                value="全部",
                label="检索范围",
                scale=1
            )
        send_btn = gr.Button("发送", variant="primary")

        with gr.Accordion("本次检索到的资料（点开查看）", open=False):
            sources_box = gr.Textbox(label="", lines=8, show_label=False)
#调用本地模型通过知识库回答的逻辑。
        send_btn.click(
            fn=chat_fn,
            inputs=[msg_box, chatbot, cat_filter],
            outputs=[msg_box, chatbot, sources_box]
        )
        msg_box.submit(
            fn=chat_fn,
            inputs=[msg_box, chatbot, cat_filter],
            outputs=[msg_box, chatbot, sources_box]
        )

    with gr.Tab("📥 添加知识"):
        gr.Markdown("把今天学到的内容粘贴进来，选择分类，点添加。")
        with gr.Row():
            add_category = gr.Dropdown(
                choices=["study", "life"],
                value="study",
                label="分类"
            )
            add_source = gr.Textbox(
                label="来源（可选）",
                placeholder="例如：今天的阅读笔记 / 某本书第3章"
            )
        add_text = gr.Textbox(
            label="内容",
            lines=10,
            placeholder="在这里粘贴或输入今天学到的内容..."
        )
        add_btn = gr.Button("添加到知识库", variant="primary")
        add_status = gr.Textbox(label="状态", interactive=False)

        add_btn.click(
            fn=add_knowledge,
            inputs=[add_text, add_category, add_source],
            outputs=[add_status]
        )
        # 添加成功后清空输入框
        add_btn.click(lambda: "", outputs=add_text)

    with gr.Tab("🗑️ 删除知识"):
        gr.Markdown("按条件筛选要删除的内容，先预览再确认。")
        with gr.Row():
            del_category = gr.Dropdown(
                choices=["全部", "study", "life"], 
                value="全部", 
                label="分类"
            )
            del_source = gr.Textbox(
                 label="来源（可选，精确匹配）", 
                 placeholder="留空则不按来源过滤"
            )
        preview_btn = gr.Button("预览要删除的内容")
        preview_box = gr.Textbox(label="预览", lines=10, interactive=False)
        delete_btn = gr.Button("确认删除", variant="stop")
        delete_status = gr.Textbox(label="状态", interactive=False)

    # 用 State 暂存要删的 ID 列表
        pending_ids = gr.State(None)

        preview_btn.click(
          fn=preview_delete,
          inputs=[del_category, del_source],
          outputs=[preview_box, pending_ids]
        )
        delete_btn.click(
          fn=confirm_delete,
          inputs=[pending_ids],
          outputs=[delete_status]
       )

demo.launch()
