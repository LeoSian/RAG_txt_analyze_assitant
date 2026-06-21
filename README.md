# Local RAG QA System (基于 C++ 的本地小说检索问答系统)

本项目是一个基于 `llama.cpp` 和现代 C++（C++23）开发的本地检索增强生成（RAG）问答系统，专门针对长篇小说（如《三国演义》、《三体》等）设计。程序包含“离线知识库构建”与“交互式流式问答”两个主要模式，全面支持多文档同时建库、智能句子边界切分以及防复读的大模型回复机制。

## 1. 依赖项安装命令

本项目依赖 `cmake` 并且需要支持 C++23 的现代编译器（例如 GCC 14+ 或 Clang 18+）。

在 Windows 环境下，推荐使用 WSL2 (如 Ubuntu 22.04) 进行编译：
```bash
sudo apt update
sudo apt install build-essential cmake git
```

> ⚠️ **编译器版本注意**：本项目遵循课程守则，控制台输出统一使用 C++23 的 `std::print`/`std::println`，因此需要 **GCC 14+**。
> Ubuntu 22.04 默认 GCC 11、24.04 默认 GCC 13 均不满足，请额外安装并指定 GCC 14：
> ```bash
> sudo add-apt-repository ppa:ubuntu-toolchain-r/test -y
> sudo apt update && sudo apt install gcc-14 g++-14
> # 配置时显式指定编译器
> cmake -B build_wsl -S . -DCMAKE_C_COMPILER=gcc-14 -DCMAKE_CXX_COMPILER=g++-14
> ```

## 2. 模型文件下载地址及放置路径

本项目使用 GGUF 格式的大语言模型（LLM）进行文本嵌入（Embedding）与生成（Generation）。模型文件较大，未包含在代码库中。请通过以下地址下载并放置到指定目录：

1. **Embedding 模型 (bge-small-zh-v1.5-f16.gguf)**
   - 作用：将文本切块转换为高维语义向量。
   - 下载地址：[Hugging Face](https://huggingface.co/BAAI/bge-small-zh-v1.5) 或 [ModelScope](https://modelscope.cn/models/ZhipuAI/bge-small-zh-v1.5/summary)
   - 放置路径：在项目根目录创建 `models` 文件夹，将其放入并重命名为 `models/bge-small-zh-v1.5-f16.gguf`

2. **Generation 模型 (qwen2.5-1.5b-instruct-q4_k_m.gguf)**
   - 作用：根据检索到的上下文流式回答用户提问。
   - 下载地址：[Hugging Face](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF)
   - 放置路径：同上，放入 `models/qwen2.5-1.5b-instruct-q4_k_m.gguf`

*注：您可以直接修改根目录下的 `config.json`，灵活调整模型路径与相关超参数。*

## 3. 编译命令示例

在项目根目录下执行以下命令进行编译（以 WSL 环境为例）：

```bash
# 生成 CMake 构建系统
cmake -B build_wsl -S .

# 启动多线程编译
cmake --build build_wsl -j4
```
*(如果是原生 Linux 环境，将 `build_wsl` 替换为 `build` 即可)*

编译完成后，会在相应的构建目录下生成 `mrag` 可执行程序。

## 4. 运行命令示例

在项目根目录运行（程序会自动加载同级目录的 `config.json`）：

### 离线建库模式 (`--ingest`)
将一本或多本 txt 格式的小说切分为文本块，通过 Embedding 模型计算语义向量，并保存到本地 `.db` 文件中。
**单文档建库：**
```bash
./build_wsl/mrag --ingest ./king3.txt ./king3.db
```
**多文档同时建库（支持按顺序传入任意数量的 txt 文件，最后一个参数为 db 文件名）：**
```bash
./build_wsl/mrag --ingest ./king3.txt ./journey_to_the_west.txt ./all_novels.db
```

### 在线问答模式 (`--chat`)
加载已构建好的知识库，启动流式问答交互。
```bash
./build_wsl/mrag --chat ./king3.db
```
- 程序支持展示**检索出处与摘要预览**，过程透明。
- 支持流式输出，并且通过暂存缓冲技术稳定拦截了大模型的 `<|im_end|>` 等控制字符。
- 如果需要调整 `top_k` 检索数量或 `temperature` 生成温度，可直接编辑 `config.json`，并在问答界面输入 `/reload` 进行**热重载**而无需重启程序。

## 5. 核心特性与已知说明

1. **自动章节识别**：通过智能正则表达式匹配（支持诸如“第一回 宴桃园豪杰三结义”、“危机纪元”等格式），文本切片会自动携带所属的章节名元数据。
2. **多文档混合建库**：系统支持将多本独立的小说通过移动迭代器安全、高效地融合进同一个知识库。
3. **输出格式强约束**：通过精细构造 ChatML 系统提示词，小助手能够做到：直接给出答案、另起一行标注引用的章节出处、针对文本未提及的问题如实回答“根据当前片段无法得到”，有效杜绝了模型瞎编（幻觉）。
4. **性能优化**：采用了 C++ 现代特性——用 `std::move` 避免不必要的深拷贝、用 RAII 严格管理 llama.cpp 底层资源以避免内存泄漏，以及基于 `priority_queue` 最小堆实现的 O(N log K) 向量检索。
