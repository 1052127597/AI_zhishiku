# 个人 AI 学习记忆助手（RAG 知识库）

## 简介
基于本地大模型与向量数据库的 RAG（检索增强生成）系统，将碎片化知识转化为可随时提问的 AI 助手，解决“记不住、找得慢”的痛点。

## 技术栈
- 向量化：BGE-M3（sentence-transformers）
- 向量数据库：ChromaDB
- 生成模型：Qwen2.5-7B-Instruct（4-bit 量化）
- 交互界面：Gradio

## 运行环境
- Ubuntu 22.04
- Python 3.10
- GPU：NVIDIA 3060 Ti（8GB）

## 安装依赖
pip install sentence-transformers chromadb transformers accelerate "bitsandbytes>=0.46.1" gradio

## 下载模型
1. BGE-M3 向量模型（自动下载或提前缓存，若离线可设置 local_files_only=True）：
   modelscope download --model BAAI/bge-m3 --local_dir ./bge_m3
2. Qwen 模型：
   modelscope download --model Qwen/Qwen2.5-7B-Instruct --local_dir ./dir

## 运行
python chat_app_03.py

## 使用示例
1. **添加知识**：上传 `.md` 格式笔记，系统自动解析 title 和 chunk 入库。
2. **对话检索**：在聊天框输入问题，例如：“Chroma 怎么安装？”
3. **查看溯源**：点开“本次检索到的资料”，可查看命中的原始笔记与向量距离（distance）。
