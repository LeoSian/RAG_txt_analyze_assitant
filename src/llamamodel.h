// 模型基类
#pragma once

#include <llama.h>
#include <string>
#include <vector>
#include "config.h"

// 区分模型运行模式，产生下面的embedding、generation两种文件
enum class ModelMode
{
    Embedding,
    Generation
};

class LlamaModelBase
{
protected:
    llama_model *model_ = nullptr;
    llama_context *ctx_ = nullptr;

    // 词汇化函数：将字符串转换为 llama_token 序列，且支持两次调用来获取精确token数
    std::vector<llama_token> tokenize(const std::string &text, bool add_special, bool parse_special = false) const;

public:
    // 构造函数，用于模型资源的初始化与分配
    explicit LlamaModelBase(ModelMode mode, const AppConfig &config);

    // 基类析构声明 virtual：通过基类指针删派生对象时才能正确析构；noexcept：析构不抛异常
    // 负责清理 llama_model 和 llama_context
    virtual ~LlamaModelBase() noexcept;

    // 禁止复制构造函数
    LlamaModelBase(const LlamaModelBase &) = delete;
    // 禁止复制赋值
    LlamaModelBase &operator=(const LlamaModelBase &) = delete;

    // 允许移动构造和移动赋值，转移所有权
    LlamaModelBase(LlamaModelBase &&other) noexcept;
    LlamaModelBase &operator=(LlamaModelBase &&other) noexcept;
};
