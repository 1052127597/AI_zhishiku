---
topic: GUI
tags: [GUI]
---

## 怎么做

### GUI安装                                        
```bash
pip install gradio
```
### GUI使用
代码文件：`/home/yaoguai/chroam/代码块/demo.py`
关键步骤（这是一个演示GUI如何使用的demo）：
```python
import gradio as gr

#这就是一个普通的 Python 函数，Gradio 没有对它做任何特殊处理。它接收一个字符串，返回一个字符串。Gradio 的哲学是：你先把业务逻辑写成普通函数，界面只是给这个函数套一层壳。
def hello(name):
    return f"你好，{name}！这是一个最小演示。"

#gr.Blocks() 是一个上下文管理器，with 块里面的所有组件都会自动挂到这个界面上。你在块里每声明一个组件，它就出现在页面上，从上到下按声明顺序排列。
#四个组件各司其职：组件，类型，作用
#gr.Markdown，静态展示，只显示文字，不能交互，不参与数据流
#name_box，输入，用户在这里打字，值会被传给函数
#btn，触发器，用户点它，触发一次函数调用
#output_box，输出，函数返回的值显示在这里
with gr.Blocks(title="Gradio 最小演示") as demo:
    gr.Markdown("# 我的第一个 Gradio 界面")
    name_box = gr.Textbox(label="你的名字", placeholder="输入点什么...")
    btn = gr.Button("点我")
    output_box = gr.Textbox(label="输出", lines=3)
#用户点击 btn→Gradio 读取 inputs=name_box 的当前值（用户打的字）→把这个值作为参数传给 fn=hello（即 hello("用户打的字")）→拿到 hello 的返回值→把返回值写进 outputs=output_box
    btn.click(fn=hello, inputs=name_box, outputs=output_box)
#启动一个本地 Web 服务器（默认端口 7860）、把 with 块里声明的所有组件渲染成网页、自动在浏览器打开。没有这一行，界面不会出现。
demo.launch()
```
