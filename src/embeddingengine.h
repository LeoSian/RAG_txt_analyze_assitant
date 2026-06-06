#pragma once
#include "llamamodel.h"

// 用 final 关键字使EmbeddingEngine类不能再被继承了
class EmbeddingEngine final : public LlamaModelBase {
public:
    // 构造函数：初始化基于 Embedding 模式的引擎
    explicit EmbeddingEngine(const AppConfig& config);

    // 生成嵌入向量，失败时将安全返回空向量
    // 采用非虚核心函数
    std::vector<float> generateEmbedding(const std::string& text);
};
