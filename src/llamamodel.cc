#include "llamamodel.h"
#include <stdexcept>
#include <print>
#include <iostream>

// 构造函数
LlamaModelBase::LlamaModelBase(ModelMode mode, const AppConfig &config)
{
    llama_model_params model_params = llama_model_default_params();
    model_params.n_gpu_layers = config.n_gpu_layers;

    // 根据传入参数mode决定使用的路径。
    std::string model_path = (mode == ModelMode::Embedding) ? config.emb_model_path : config.gen_model_path;

    model_ = llama_model_load_from_file(model_path.c_str(), model_params); // std::string 转成 C 风格 const char*，因为 llama 是 C 库、只认 char*
    if (model_ == nullptr)
    {
        // 要求：模型文件不存在时，抛出 std::runtime_error， 并携带可读路径信息
        throw std::runtime_error("模型文件加载失败，请检查路径是否正确: " + model_path);
    }

    llama_context_params ctx_params = llama_context_default_params();
    if (mode == ModelMode::Embedding)
    {
        ctx_params.n_ctx = config.emb_n_ctx;
        ctx_params.n_batch = config.emb_n_batch;
        ctx_params.n_ubatch = config.emb_n_ubatch;
        ctx_params.embeddings = true;
        ctx_params.pooling_type = LLAMA_POOLING_TYPE_MEAN;
    }
    else
    {
        ctx_params.n_ctx = config.gen_n_ctx;
        ctx_params.n_batch = config.gen_n_batch;
        ctx_params.n_ubatch = config.gen_n_ubatch;
        ctx_params.embeddings = false;
    }

    ctx_ = llama_init_from_model(model_, ctx_params);
    if (ctx_ == nullptr) // context 没建成，先把已加载的 model 释放掉再抛
    {
        llama_model_free(model_);
        throw std::runtime_error("模型上下文(context)创建失败！");
    }
}

// 析构函数

LlamaModelBase::~LlamaModelBase() noexcept
{
    if (ctx_ != nullptr) // 先放 context，因为context基于model建立出的
    {
        llama_free(ctx_);
    }
    if (model_ != nullptr) // 再放 model
    {
        llama_model_free(model_);
    }
}

// 移动构造函数
LlamaModelBase::LlamaModelBase(LlamaModelBase &&other) noexcept
{
    model_ = other.model_;
    ctx_ = other.ctx_;
    other.model_ = nullptr;
    other.ctx_ = nullptr;
}

// 移动赋值
LlamaModelBase &LlamaModelBase::operator=(LlamaModelBase &&other) noexcept
{

    if (this == &other) // 自己赋值给自己，直接返回就行
    {
        return *this;
    }

    // 依次释放原有资源
    if (ctx_ != nullptr)
        llama_free(ctx_);
    if (model_ != nullptr)
        llama_model_free(model_);

    model_ = other.model_;
    ctx_ = other.ctx_;

    other.model_ = nullptr;
    other.ctx_ = nullptr;

    return *this;
}

// 两次调用来获取精确 token 数:第一次用空缓冲调用，函数返回「需要多大空间」（这里以负数形式返回）；第二次按这个大小开好 vector，再调一次真正把 token 填进去。
std::vector<llama_token> LlamaModelBase::tokenize(const std::string &text, bool add_special, bool parse_special) const
{
    std::vector<llama_token> tokens;
    // llama 遇到非法 UTF-8（比如 GBK 乱码）可能异常，这里接住，不让一段坏文本搞崩整个程序。
    try
    {
        // 第一次调用
        int n_tokens = llama_tokenize(llama_model_get_vocab(model_), text.c_str(), text.length(), nullptr, 0, add_special, parse_special);

        // 第二次调用。
        if (n_tokens < 0)
        {
            tokens.resize(-n_tokens); // 把负数变正
            llama_tokenize(llama_model_get_vocab(model_), text.c_str(), text.length(), tokens.data(), tokens.size(), add_special, parse_special);
        }
        else if (n_tokens > 0)
        {
            tokens.resize(n_tokens);
            llama_tokenize(llama_model_get_vocab(model_), text.c_str(), text.length(), tokens.data(), tokens.size(), add_special, parse_special);
        }
    }
    catch (const std::exception &e)
    {
        // llama.cpp 可能会在遇到非标准 UTF-8（如 GBK）时抛出 invalid codepoint 异常
        std::println(stderr, "Warning: Tokenization failed ({}). Skipping this text.", e.what());
    }
    return tokens;
}
