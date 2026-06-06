# Local RAG QA System - 设计说明文档

## 1. 系统架构图
系统采用经典的 RAG (Retrieval-Augmented Generation) 架构，整体分为离线建库和在线问答两条链路，由 `MragApp` 统一调度。由于依赖注入的设计，代码做到了高度解耦。

```mermaid
graph TD
    Config[config.json] --> AppConfig(AppConfig)
    AppConfig --> MragApp
    
    subgraph 离线建库链路
        Txt[小说 TXT] --> DocumentProcessor
        DocumentProcessor --> |生成 Chunks| EmbeddingEngine
        EmbeddingEngine --> |追加向量| VectorDB
        VectorDB --> |序列化| DBFile[(knowledge.db)]
    end
    
    subgraph 在线问答链路
        DBFile --> |反序列化| VectorDB_Chat(VectorDatabase)
        User[用户输入] --> EmbeddingEngine_Chat(EmbeddingEngine)
        EmbeddingEngine_Chat --> |Query Vector| VectorDB_Chat
        VectorDB_Chat --> |Top K Chunks| GenerationEngine
        GenerationEngine --> |Streaming| Output[控制台输出]
    end
    
    MragApp --> 离线建库链路
    MragApp --> 在线问答链路
```

## 2. 各类职责说明

### 2.1 核心组件
*   **`AppConfig`**：负责解析 `config.json`，集中管理模型路径、层数、检索参数等。如果文件不存在或解析失败，能提供合理的默认值。
*   **`DocumentProcessor`**：静态工具类。负责读取 UTF-8 文本，提取章节名，并根据设置的 `chunk_size` 和 `overlap_size` 将文本切分。内部实现了 `nextUtf8Boundary` 以确保多字节字符不被截断。
*   **`Chunk`**：作为系统中流转的基本数据单元，封装了 ID、文本、章节元数据以及生成的特征向量。自身提供了二进制的 `serialize` 和 `deserialize` 能力。
*   **`VectorDatabase`**：底层利用 `std::vector<Chunk>` 存储数据，使用 `std::priority_queue`（最小堆）实现高效的 $O(N \log K)$ Top-K 余弦相似度检索。负责数据库的磁盘持久化，包含 Magic Number 校验。

### 2.2 模型与引擎封装 (RAII & 继承体系)
*   **`LlamaModelBase`**：模型管理基类，负责封装 `llama_model*` 和 `llama_context*`。严格遵循 C++ **五法则**（禁用拷贝、实现 `noexcept` 移动），并在析构函数中释放资源，保证内存安全。
*   **`EmbeddingEngine`**：继承自 `LlamaModelBase`，负责将输入的文本（Chunk 或 Query）转换为高维浮点向量。
*   **`GenerationEngine`**：继承自 `LlamaModelBase`，负责拼接 ChatML 格式的 Prompt，维护采样链 (`llama_sampler`)，并以流式输出的方式打印大模型的推理结果。

### 2.3 应用顶层
*   **`MragApp`**：作为整个系统的入口门面。内部利用声明顺序（`BackendGuard` 先声明，引擎后声明）的技巧，确保 `llama_backend_init` 最先执行，并在所有模型释放后再执行 `llama_backend_free`。

## 3. 面向对象原则与 C++ 特性应用
*   **RAII 与所有权**：全系统杜绝了裸指针传递，对于 `llama.cpp` 返回的局部资源（如 `llama_batch`, `llama_sampler`），都在异常可能发生前确保了释放；对于跨越函数周期的资源（模型、上下文），则交由基类析构管理。
*   **C++23 特性**：放弃 `<iostream>` 的 `cout` 运算符重载方式，全方位应用 `<print>` 库提供的 `std::print` 和 `std::println`，实现类型安全的格式化输出。
*   **强异常安全**：由于构造函数没有返回值，对于 `LlamaModelBase` 的初始化、文件系统的打开失败等，系统均通过 `throw std::runtime_error` 在第一时间报错并拦截，绝不建立非法的半成品对象。
*   **零法则**：`AppConfig`、`Chunk`、`VectorDatabase` 等组合了 `std::string` 和 `std::vector` 的值类型对象，直接运用零法则，将内存管理完全委托给标准库。
