#pragma once

#include <llama.h>
#include <string>
#include <vector>
#include "config.h"

// 区分模型运行模式
enum class ModelMode { Embedding, Generation };

class LlamaModelBase {
protected:
    llama_model* model_ = nullptr;
    llama_context* ctx_ = nullptr;

    // 词汇化函数：将字符串转换为 llama_token 序列
    std::vector<llama_token> tokenize(const std::string& text, bool add_special, bool parse_special = false) const;

public:
    // 构造函数用于模型资源的初始化与分配
    explicit LlamaModelBase(ModelMode mode, const AppConfig& config);
    
    // 必须声明虚析构函数以防派生类切片，noexcept 确保异常安全
    // 负责清理 llama_model 和 llama_context
    virtual ~LlamaModelBase() noexcept;

    // 禁用拷贝语义，强调唯一所有权
    LlamaModelBase(const LlamaModelBase&) = delete;
    LlamaModelBase& operator=(const LlamaModelBase&) = delete;

    // 允许移动语义，转移所有权
    LlamaModelBase(LlamaModelBase&& other) noexcept;
    LlamaModelBase& operator=(LlamaModelBase&& other) noexcept;
};
