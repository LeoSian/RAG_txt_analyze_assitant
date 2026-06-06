# Local RAG QA System

本项目是一个基于 `llama.cpp` 和现代 C++（C++23）开发的本地检索增强生成（RAG）问答系统。

## 1. 依赖项安装命令
在 Linux (推荐 Ubuntu 22.04 / 24.04) 下，执行以下命令安装基础编译工具与依赖：
```bash
sudo apt update
sudo apt install build-essential cmake git
```

## 2. 模型文件下载地址及放置路径
由于模型文件较大，未包含在代码库中。请通过以下地址下载并放置到指定目录：

1. **Embedding 模型 (bge-small-zh-v1.5-f16.gguf)**
   - 下载地址：[Hugging Face](https://huggingface.co/BAAI/bge-small-zh-v1.5) 或 [ModelScope](https://modelscope.cn/models/ZhipuAI/bge-small-zh-v1.5/summary)
   - 放置路径：在项目根目录创建 `models` 文件夹，将其重命名放入 `models/bge-small-zh-v1.5-f16.gguf`

2. **Generation 模型 (qwen2.5-7b-instruct-q4_k_m.gguf)**
   - 下载地址：[Hugging Face](https://huggingface.co/Qwen/Qwen2.5-7B-Instruct-GGUF)
   - 放置路径：同上放入 `models/qwen2.5-7b-instruct-q4_k_m.gguf`

*注：你可以修改 `config.json` 里的路径以适应你实际放置的位置。*

## 3. 编译命令示例
本项目要求至少支持 C++23 的编译器。
```bash
mkdir build
cd build
cmake ..
make -j4
```
编译完成后，会在 `build` 目录下生成 `mrag` 可执行程序。

## 4. 运行示例
在项目根目录运行（以保证能够正确读取当前目录下的 `config.json`）：

**离线建库模式**
```bash
./build/mrag --ingest novel.txt knowledge.db
```

**在线问答模式**
```bash
./build/mrag --chat knowledge.db
```

## 5. 已知问题或局限性说明
1. **多文档建库**：本版本默认读取单个文本文件作为建库输入。若需支持批量摄入多本小说（加分项），需要额外封装一个文件夹遍历功能。
2. **极长段落解析**：如果文本中存在长度远远超过 `chunk_size` 且全无中文换行与标点符号的一长串乱码或长句，当前的 `findSentenceBoundary` 会退化回按 `chunk_size` 硬切割（但会确保符合 UTF-8 边界），可能会轻微破坏这段乱码的语义完整性，但这对于正常排版的小说几乎不会发生。
3. **C++23 兼容性**：项目使用了 `<print>` 头文件。请务必使用较新的 GCC 14 或 Clang 18 编译器，否则编译阶段会提示找不到该头文件。
