# MRAG (Micro RAG) 系统设计文档

本文档详细介绍了本项目（基于 `llama.cpp` 的本地检索增强生成问答系统）的架构设计、核心模块职责、关键技术实现细节以及已知局限性。

## 1. 系统架构图

本系统分为两个主要工作流：**离线知识库构建（Ingest）** 和 **在线交互式问答（Chat）**。

```mermaid
graph TD
    subgraph "核心配置层"
        Config[AppConfig / config.json]
    end

    subgraph "离线建库流 (Ingest)"
        TXT[Raw Text Files] -->|读取与智能正则| DP[DocumentProcessor]
        DP -->|切分为 Chunk| EE1[EmbeddingEngine]
        EE1 -->|llama_get_embeddings_seq| Vector[Vector Array]
        Vector -->|写入| DB[VectorDatabase]
        DB -->|二进制持久化| Disk[(Local .db File)]
    end

    subgraph "在线问答流 (Chat)"
        User[User Query] --> EE2[EmbeddingEngine]
        EE2 -->|Query Vector| Search[Top-K Cosine Search]
        Disk -.->|加载反序列化| DB2[VectorDatabase]
        DB2 --> Search
        Search -->|Retrieved Chunks| Context[Prompt Assembly]
        Context --> GE[GenerationEngine]
        GE -->|Stream Decode & Holdback| Output[Final Answer]
    end

    Config -.-> EE1
    Config -.-> EE2
    Config -.-> GE
    Config -.-> DP
```

---

## 2. 核心类与职责说明

系统采用高度模块化的面向对象（OOP）设计，各司其职，遵循单一职责原则。

### 2.1 基础设施层
- **`AppConfig` (config.h / config.cc)**
  - **职责**：负责解析 `config.json`，集中管理超参数（模型路径、GPU 层数、Chunk 长度、检索 Top-K、采样温度等）。
  - **亮点**：支持在问答界面通过 `/reload` 命令热重载，无需重启应用即可切换模型或调整采样参数。

- **`Chunk` (chunk.h / chunk.cc)**
  - **职责**：作为数据载体（Value Object），封装文本片段的 ID、原始内容、元数据（章节名）及其对应的语义向量。
  - **亮点**：提供底层的二进制序列化/反序列化（`serialize` / `deserialize`）方法，结合 `reinterpret_cast` 实现紧凑的 I/O。

### 2.2 数据处理层
- **`DocumentProcessor` (document.h / document.cc)**
  - **职责**：读取外部 txt 文本文件，并使用滑动窗口（Chunk Size + Overlap）将长文本切分为小片段。
  - **亮点**：
    1. 包含 `findSentenceBoundary` 和 `nextUtf8Boundary` 确保切分不会把 UTF-8 中文切碎导致乱码。
    2. 使用 `std::regex` 智能提取章节标题（支持“第X回”和“危机纪元”等格式），丰富 Chunk 的元数据。

- **`VectorDatabase` (vectordatabase.h / vectordatabase.cc)**
  - **职责**：在内存中维护 Chunk 集合，负责向磁盘的持久化保存与加载，以及执行相似度检索。
  - **亮点**：使用 `std::priority_queue` 配合自定义的 `CompareMinHeap`，以 $O(N \log K)$ 的时间复杂度高效执行 Top-K 余弦相似度搜索。

### 2.3 大模型驱动层 (基于 llama.cpp)
- **`LlamaModelBase` (llamamodel.h / llamamodel.cc)**
  - **职责**：作为大模型的基类，封装 `llama_model` 和 `llama_context` 的初始化及生命周期。
  - **亮点**：应用了 **RAII（资源获取即初始化）** 和现代 C++ 的**移动语义（Move Semantics）**，妥善管理了 C 风格的裸指针。

- **`EmbeddingEngine` (继承自 LlamaModelBase)**
  - **职责**：利用 BGE-Small 等嵌入模型，将输入文本转换为高维浮点数组（语义向量）。
  - **亮点**：配置 `LLAMA_POOLING_TYPE_MEAN`（均值池化），并通过 `batch.logits[i] = true` 激活所有 token 状态，最终使用 `llama_get_embeddings_seq` 提取序列级语义向量，有效解决了长文本嵌入失效的问题。

- **`GenerationEngine` (继承自 LlamaModelBase)**
  - **职责**：负责根据组装好的 ChatML 格式 Prompt 自回归生成最终回答。
  - **亮点**：
    1. **指令约束**：通过 System Prompt 约束模型只依据[参考上下文]作答、标注出处章节，且在上下文没有答案时回答“根据当前片段无法得知”，避免编造（幻觉）。
    2. **防泄露缓冲区 (Holdback Buffer)**：由于模型是逐字符输出，特殊的控制词 `<|im_end|>` 可能污染终端。引擎内部实现了一个滑动探测窗口，精准拦截控制词前缀，实现了干净的流式打印。
    3. 局部 RAII 防护机制（`LlamaBatchGuard` / `LlamaSamplerGuard`），确保任何阶段由于异常或结束导致退出时，都不会造成内存泄漏。

### 2.4 应用编排层
- **`MragApp` (mragapp.h / mragapp.cc)**
  - **职责**：应用的顶层大管家。组装并协调所有模块，暴露出 `buildKnowledgeBase` 和 `chatLoop` 两个顶层业务接口。
  - **亮点**：通过 `BackendGuard` 封装全局 `llama_backend_init/free` 调用；并在 `main.cc` 中由 `LlamaLoggerGuard` 注册空日志回调，屏蔽 llama.cpp 底层日志，提供整洁的 CLI 交互界面。

---

## 3. 关键架构决策与技术亮点

1. **移动语义（Move Semantics）的运用**
   在 `DocumentProcessor` 生成大量的 Chunk 时，没有使用深拷贝，而是使用了 `std::make_move_iterator` 和 `std::move`，直接转移 `std::string` 和 `std::vector` 的内存控制权——避免了对 N 个 Chunk 内容的深拷贝（每个 Chunk 只转移内部指针，不复制底层数据）。
   
2. **严格的内存安全 (RAII 贯彻始终)**
   由于 `llama.cpp` 是一个典型的 C 语言库，到处充斥着手动内存申请与释放的陷阱。本系统通过设计 `LlamaBatchGuard` 等封装，将所有资源释放动作绑定在 C++ 的栈展开机制（析构函数）中，有效消除了潜在的内存泄漏点。

3. **应对复读与长上下文崩坏的策略**
   小参数量化模型容易进入“复读机”状态、反复输出同一段。引擎通过：
   - 在采样链最前加入**重复惩罚**（`llama_sampler_init_penalties`），压制反复复读（不改变 top_k→top_p→temperature→dist 的相对顺序）。
   - 关闭 `parse_special` 防止非法词组崩溃。
   - 检测 EOS/EOG 控制词立即终止解码循环。
   多管齐下保障了系统的健壮性。

---

## 4. 已知局限性 (Known Limitations)

1. **跨章节或深度推理能力受限**：由于受限于小型量化模型（1.5B）以及基于字面相似度的向量检索（Embedding），对于“关羽使用的武器”这类在原文中表述为“云长造青龙偃月刀”的细节，向量检索很难将问题与相隔较远或字词差异过大的原文强行关联，从而导致大模型返回“根据当前片段无法得到”。
2. **纯 CPU 推理速度**：尽管配置了 `-j4` 及多线程优化，且由于环境因素未能深度绑定 GPU 推理（如 CUDA），生成长文本的速度仍有提升空间。
3. **中文标点截断的极限情况**：如果遇到了全篇没有任何正规标点（或全角标点）的极端死板文本，句子边界切分算法只能退化为单纯的 UTF-8 字节硬切分，可能导致长句被斩断，稍微影响大模型的上下文理解。
