import gradio as gr
import chromadb
import torch
import uuid
import re
from datetime import datetime
from sentence_transformers import SentenceTransformer
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

# ============ 全局：启动时只加载一次 ============
print("加载 BGE-M3...")
embed_model = SentenceTransformer("BAAI/bge-m3", local_files_only=True)

print("连接 Chroma...")
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_or_create_collection(name="learning_notes")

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
def normalize_content(content):
    """Gradio 6 的 content 可能是 str 或内容块列表，统一成纯文本"""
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


# ============ 新格式解析 ============
# 二级标题 → 知识类型。按前缀匹配，"## 是什么？" 也能命中
CATEGORY_MAP = [
    ("是什么", "concept"),
    ("怎么做", "howto"),
    ("怎么解决", "troubleshoot"),
]

# 新增：下拉框显示的中文 → Chroma 里存的英文
DISPLAY_TO_CATEGORY = {
    "是什么": "concept",
    "怎么做": "howto",
    "怎么解决": "troubleshoot",
}

def _parse_front_matter(text):
    """解析文件开头的 --- topic/tags/date ---，返回 (正文, topic, tags, date)"""
    topic = "未分类"
    tags = []
    date = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    m = re.match(r'^---\s*\n(.*?)\n---\s*\n?', text, re.DOTALL)
    if not m:
        return text, topic, tags, date

    body = text[m.end():]
    for line in m.group(1).split("\n"):
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        k, v = k.strip(), v.strip()
        if k == "topic":
            topic = v
        elif k == "tags":
            v = v.strip("[]")
            tags = [t.strip() for t in v.split(",") if t.strip()]
        elif k == "date":
            date = v

    if not tags:
        tags = [topic]
    return body, topic, tags, date


def _split_sections(body):
    """
    逐行扫描，按 ## / ### 切分，代码块内部不切。
    返回 [(h2标题, h3标题, 内容)]。
    """
    lines = body.split("\n")
    h2, h3 = "", ""
    buf = []
    in_code = False
    sections = []

    for line in lines:
        # 代码块开关：遇到 ``` 翻转状态，并把这一行计入内容
        if line.strip().startswith("```"):
            in_code = not in_code
            buf.append(line)
            continue

        # 代码块外面才识别标题
        if not in_code and re.match(r'^##\s+', line):
            text = "\n".join(buf).strip()
            if text:
                sections.append((h2, h3, text))
            buf = []
            h2 = re.sub(r'^##\s+', '', line).strip()
            h3 = ""
            continue

        if not in_code and re.match(r'^###\s+', line):
            text = "\n".join(buf).strip()
            if text:
                sections.append((h2, h3, text))
            buf = []
            h3 = re.sub(r'^###\s+', '', line).strip()
            continue

        buf.append(line)

    text = "\n".join(buf).strip()
    if text:
        sections.append((h2, h3, text))
    return sections


def parse_note(md_text, chunk_size=400):
    """解析一份新格式笔记，返回 [(chunk文本, 元数据dict), ...]"""
    body, topic, tags, date = _parse_front_matter(md_text)
    sections = _split_sections(body)

    results = []
    for h2, h3, content in sections:
        # 1. 由二级标题决定 category
        category = "concept"
        for key, cat in CATEGORY_MAP:
            if h2.startswith(key):
                category = cat
                break

        title = h3 if h3 else h2
        base_meta = {
            "category": category,
            "topic": topic,
            "tags": tags,
            "source": topic,
            "date": date,
            "title": title,
        }

        # 2. 含代码块的子块整体保留，不切碎
        if "```" in content:
            results.append((content, {**base_meta, "chunk_type": "code"}))
            continue

        # 3. 纯文本子块再按段落/句号切
        for c in split_text(content, chunk_size):
            c = c.strip()
            if c:
                results.append((c, {**base_meta, "chunk_type": "text"}))

    return results


# ============ 模型生成 ============
def generate_answer(messages):
    """messages: List[dict]，返回模型生成的纯文本答案"""
    if getattr(tokenizer, "chat_template", None):
        input_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    else:
        lines = [f"{m['role']}: {m['content']}" for m in messages]
        input_text = "\n".join(lines) + "\nassistant:"

    inputs = tokenizer(input_text, return_tensors="pt").to(model.device)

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


# ============ 对话：检索知识库 + 生成回答 ============
def chat_fn(message, history, category_filter):
    """返回 (清空输入框, 更新后的 history, 检索资料文本)"""
    if not message.strip():
        return "", history, ""

    # 只保留最近 10 条，规范化 content
    normalized_history = []
    for m in history[-10:]:
        normalized_history.append({
            "role": m["role"],
            "content": normalize_content(m["content"])
        })

    # 问题 → 向量 → 按类型过滤检索 Top-5
    query_vector = embed_model.encode([message], normalize_embeddings=True).tolist()
    if category_filter == "全部":
        results = collection.query(query_embeddings=query_vector, n_results=5)
    else:
        results = collection.query(
            query_embeddings=query_vector,
            n_results=5,
            where={"category": DISPLAY_TO_CATEGORY[category_filter]}
        )

    docs = results.get("documents") or []
    dists = results.get("distances") or []
    contexts = docs[0] if docs and docs[0] else []
    distances = dists[0] if dists and dists[0] else []

    # 拼 prompt：资料 + 问题
    if contexts:
        context_text = "\n\n".join(f"[资料{i+1}] {c}" for i, c in enumerate(contexts))
        prompt = f"""请只根据下面提供的资料回答问题。如果资料中没有答案，就回答“资料中没有相关信息”，不要编造。

{context_text}

问题：{message}
答案："""
    else:
        prompt = f"知识库中没有检索到相关资料。请直接回答：{message}"

    messages_for_model = normalized_history + [{"role": "user", "content": prompt}]
    answer = generate_answer(messages_for_model)

    # 更新 history：存用户原始问题，不存拼了资料的长 prompt
    new_history = history + [
        {"role": "user", "content": message},
        {"role": "assistant", "content": answer}
    ]

    # 检索资料展示文本
    if contexts:
        sources_text = "\n\n".join(
            f"[{i+1}] distance={d:.4f}\n{c}"
            for i, (c, d) in enumerate(zip(contexts, distances))
        )
    else:
        sources_text = "（未检索到资料）"

    return "", new_history, sources_text


# ============ 添加知识：从文件或粘贴内容解析 ============
def add_from_input(filepath, text):
    # 1. 优先读上传的文件
    if isinstance(filepath, list):
        filepath = filepath[0] if filepath else None

    if filepath:
        try:
            with open(filepath, "r", encoding="utf-8") as f:
                md = f.read()
        except Exception as e:
            return f"读取文件失败：{e}"
    elif text and text.strip():
        md = text
    else:
        return "请上传 .md 文件，或粘贴笔记内容。"

    # 2. 解析
    parsed = parse_note(md)
    if not parsed:
        return "没有解析出任何内容。检查格式：front matter + `## 是什么/怎么做/怎么解决` + `### 小节`。"

    texts = [p[0] for p in parsed]
    metas = [p[1] for p in parsed]

    # 3. 编码 + 入库
    vectors = embed_model.encode(texts, normalize_embeddings=True).tolist()
    batch_id = uuid.uuid4().hex[:8]
    ids = [f"{m['category']}_{batch_id}_{i}" for i, m in enumerate(metas)]

    collection.upsert(
        documents=texts,
        embeddings=vectors,
        ids=ids,
        metadatas=metas
    )

    # 4. 返回解析报告，方便确认每块分类是否正确
    lines = [
        f"✅ 已添加 {len(parsed)} 个 chunk",
        f"topic = {metas[0]['topic']}，tags = {metas[0]['tags']}\n",
    ]
    for i, (t, m) in enumerate(parsed):
        preview = t.replace("\n", " ")[:45]
        lines.append(
            f"[{i+1}] {m['category']:12s} | {m['title']:22s} | {m['chunk_type']:4s} | {preview}..."
        )
    return "\n".join(lines)


# ============ 删除知识 ============
def preview_delete(category_filter, source_filter):
    """先查出符合条件的记录，展示给用户确认"""
    conditions = []
    if category_filter != "全部":
        conditions.append({"category": DISPLAY_TO_CATEGORY[category_filter]})
    if source_filter.strip():
        conditions.append({"source": source_filter.strip()})

    if not conditions:
        targets = collection.get()
    elif len(conditions) == 1:
        targets = collection.get(where=conditions[0])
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
CATEGORY_CHOICES = ["全部", "是什么", "怎么做", "怎么解决"]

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
                choices=CATEGORY_CHOICES,
                value="全部",
                label="知识类型",
                scale=1
            )
        send_btn = gr.Button("发送", variant="primary")

        with gr.Accordion("本次检索到的资料（点开查看）", open=False):
            sources_box = gr.Textbox(label="", lines=8, show_label=False)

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
        gr.Markdown("""上传 `.md` 文件，或直接粘贴内容。格式要求：

- 文件开头写 front matter：`topic` 和 `tags`
- 用 `## 是什么` / `## 怎么做` / `## 怎么解决` 分节
- 用 `### 小节名` 切子块
- 代码块用 ` ``` ` 成对包起来，代码块里只放能直接执行的命令
""")
        file_input = gr.File(
            label="上传 .md 文件（优先）",
            file_types=[".md"],
            type="filepath"
        )
        text_input = gr.Textbox(
            label="或粘贴笔记内容",
            lines=12,
            placeholder="---\ntopic: Chroma\ntags: [Chroma, 向量数据库]\n---\n\n## 是什么\n..."
        )
        add_btn = gr.Button("解析并添加", variant="primary")
        add_status = gr.Textbox(label="解析结果", lines=12, interactive=False)

        add_btn.click(
            fn=add_from_input,
            inputs=[file_input, text_input],
            outputs=[add_status]
        )

    with gr.Tab("🗑️ 删除知识"):
        gr.Markdown("按条件筛选要删除的内容，先预览再确认。")
        with gr.Row():
            del_category = gr.Dropdown(
                choices=CATEGORY_CHOICES,
                value="全部",
                label="知识类型"
            )
            del_source = gr.Textbox(
                label="来源（即 topic，精确匹配）",
                placeholder="例如：Chroma / BGE-M3"
            )
        preview_btn = gr.Button("预览要删除的内容")
        preview_box = gr.Textbox(label="预览", lines=10, interactive=False)
        delete_btn = gr.Button("确认删除", variant="stop")
        delete_status = gr.Textbox(label="状态", interactive=False)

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
