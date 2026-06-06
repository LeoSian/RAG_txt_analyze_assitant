#pragma once

#include "llamamodel.h"
#include "chunk.h"
#include <vector>
#include <string>

// 用 final 关键字，明确表示这个类已经到底了，不能再被继承
class GenerationEngine final : public LlamaModelBase {
public:
    // 构造函数：初始化基于生成模式的 Llama 引擎
    explicit GenerationEngine(const AppConfig& config);
    
    // 组装 ChatML 提示词并流式输出结果，遇到异常能安全退出
    void generateStream(const std::string& query, const std::vector<Chunk>& chunks, const AppConfig& config);
};
