import gradio as gr
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig

# ============ 全局：启动时只加载一次模型 ============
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
print("模型加载完成。")

#把 Gradio 6 的 content（可能是 str 或内容块列表）统一成纯文本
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

# ============ 核心：接收一条消息 + 历史，返回回复 ============
def chat(message, history):
    # history 是 [{"role": "user"/"assistant", "content": "..."}] 格式
    # 只保留最近 10 条，防止对话太长超出模型上下文窗口
    recent_history = history[-10:] if len(history) > 10 else history
    print(recent_history)
    # 关键：把 history 里每条消息的 content 规范化成字符串
    normalized_history = [
        {"role": m["role"], "content": normalize_content(m["content"])}
        for m in recent_history
    ]
    print(normalized_history)
    messages = normalized_history + [{"role": "user", "content": message}]
    print(messages)

    # 有 chat_template 就用它（指令微调模型效果更好）,这一步是为了将对话列表转换成模型能听懂的对话模版文本。
    if getattr(tokenizer, "chat_template", None):
# 第一段：渲染 —— 列表 → 字符串
        input_text = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )
    else:
        # base 模型没有模板，手动拼一个简单格式
        lines = [f"{m['role']}: {m['content']}" for m in messages]
        input_text = "\n".join(lines) + "\nassistant:"
# 第二段：分词 —— 字符串 → token id
    inputs = tokenizer(input_text, return_tensors="pt").to(model.device)

    with torch.no_grad():
# 第三段：张量送进模型    
        output_ids = model.generate(
            **inputs,
            max_new_tokens=512,
            do_sample=False,          # 贪心解码，先保证稳定
            repetition_penalty=1.05,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    # 只解码新生成的部分，跳过输入
    new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
    answer = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
    return answer if answer else "（模型没有生成内容）"

# ============ Gradio 聊天界面 ============
demo = gr.ChatInterface(
    fn=chat,
    title="本地模型对话",
    description="直接和本地模型聊天。这一版还没有接入知识库检索。",
    examples=["你好，请介绍一下你自己", "用一句话解释什么是注意力机制"],
)

demo.launch()
