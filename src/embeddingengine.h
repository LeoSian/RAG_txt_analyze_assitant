// 向量引擎:文字化为语义向量
#pragma once
#include "llamamodel.h"

// LlamaModelBase子类
//  用 final 关键字使EmbeddingEngine类不能再被继承了
class EmbeddingEngine final : public LlamaModelBase
{
public:
    // 构造函数
    explicit EmbeddingEngine(const AppConfig &config);

    // 生成嵌入向量，失败时将安全返回空向量
    // 采用非虚核心函数
    std::vector<float> generateEmbedding(const std::string &text);

private:
    // 清理输入文本末尾残缺的 UTF-8 多字节序列，避免送入模型时崩溃
    static std::string sanitizeUtf8(const std::string &text);
};
