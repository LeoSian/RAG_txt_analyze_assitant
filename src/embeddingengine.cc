#include "embeddingengine.h"
#include <stdexcept>
#include <iostream>
#include <print>
#include <algorithm>

// 构造函数
//  直接用基类构造函数，进行初始化列表，来实现构造
EmbeddingEngine::EmbeddingEngine(const AppConfig &config)
    : LlamaModelBase(ModelMode::Embedding, config) {}

// 匿名命名空间：把 LlamaBatchGuard 限制在本文件内，避免和 generationengine.cc 里同名冲突。
// （更优做法：把它抽成一个公共头去重；这里为严格贴合作业 6.1 规定的文件结构，两个引擎各留一份）
namespace
{
    // batch 守卫：构造时申请 llama_batch，析构时自动释放(RAII)
    class LlamaBatchGuard final
    {
    public:
        llama_batch batch_;

        // 构造就申请
        explicit LlamaBatchGuard(size_t n_tokens)
        {
            batch_ = llama_batch_init(n_tokens, 0, 1);
        }

        // 析构就释放(noexcept，析构里不抛异常)
        ~LlamaBatchGuard() noexcept
        {
            llama_batch_free(batch_);
        }

        // 一份资源只该有一个主人，禁止复制
        LlamaBatchGuard(const LlamaBatchGuard &) = delete;
        LlamaBatchGuard &operator=(const LlamaBatchGuard &) = delete;
    };
}

// 从尾部回退，丢弃不完整的 UTF-8 多字节序列，保证送入模型的文本合法
std::string EmbeddingEngine::sanitizeUtf8(const std::string &text)
{
    if (text.empty())
        return text;

    size_t len = text.size();
    // 找到最后一个 UTF-8 起始字节（非 10xxxxxx 的延续字节）
    size_t last_start = len;
    while (last_start > 0 && (static_cast<unsigned char>(text[last_start - 1]) & 0xC0) == 0x80)
    {
        --last_start;
    }
    if (last_start == 0)
        return text;
    --last_start;

    // 根据起始字节判断该字符应有的字节数
    unsigned char lead = static_cast<unsigned char>(text[last_start]);
    size_t expected = 1;
    if ((lead & 0x80) == 0x00)
        expected = 1; // 0xxxxxxx
    else if ((lead & 0xE0) == 0xC0)
        expected = 2; // 110xxxxx
    else if ((lead & 0xF0) == 0xE0)
        expected = 3; // 1110xxxx
    else if ((lead & 0xF8) == 0xF0)
        expected = 4; // 11110xxx

    // 末尾字符的实际字节数不足，说明被截断，丢弃这段残缺序列
    if (last_start + expected > len)
    {
        return text.substr(0, last_start);
    }
    return text;
}

// 主函数
std::vector<float> EmbeddingEngine::generateEmbedding(const std::string &text)
{
    // 1. 先清理残缺的 UTF-8 序列，再进行后续处理
    std::string clean_text = sanitizeUtf8(text);

    llama_memory_clear(llama_get_memory(ctx_), true);

    std::vector<llama_token> tokens = tokenize(clean_text, true, false); // 不解析控制词
    if (tokens.empty())
    {
        return {}; // 词汇化失败（如非标准编码），安全返回空向量
    }

    // 截断上限取 n_ctx 与 n_batch 的较小值，避免超出 batch 容量
    uint32_t limit = std::min(llama_n_ctx(ctx_), llama_n_batch(ctx_));
    if (tokens.size() > limit)
    {
        std::println(stderr, "Warning: Text too long ({} tokens) for embedding. Truncating to {}.", tokens.size(), limit);
        tokens.resize(limit);
    }

    LlamaBatchGuard bg(tokens.size());
    llama_batch &batch = bg.batch_;

    for (size_t i = 0; i < tokens.size(); i++)
    {
        batch.token[batch.n_tokens] = tokens[i];
        batch.pos[batch.n_tokens] = i;
        batch.n_seq_id[batch.n_tokens] = 1;
        batch.seq_id[batch.n_tokens][0] = 0;
        // 嵌入对每个 token 都设 logits=true（按 llama.cpp 官方 embedding 示例 batch_add_seq 的写法）。
        // 注：作业 3.6 写"最后一个 token"，那其实是生成模型的批次写法；嵌入要全设 true 才能取到正确的池化向量。
        batch.logits[batch.n_tokens] = true;
        batch.n_tokens++;
    }

    // 若 llama_decode 失败，打印错误并安全返回空向量，而不是直接 crash
    if (llama_decode(ctx_, batch) != 0)
    {
        std::println(stderr, "Error: llama_decode failed during embedding.");
        return {};
    }

    // 当 pooling_type = MEAN 时，优先使用 _seq 版本取序列级别的均值池化嵌入
    // 直接用 llama_get_embeddings() 拿到的是 per-token 原始输出，不是正确的语义向量
    float *embd = llama_get_embeddings_seq(ctx_, 0);
    if (embd == nullptr)
    {
        // 回退：部分模型/配置下 _seq 取不到，改用全局嵌入指针兜底
        embd = llama_get_embeddings(ctx_);
    }
    if (embd == nullptr)
    {
        std::println(stderr, "Error: failed to get embeddings.");
        return {};
    }

    int n_embd = llama_model_n_embd(model_);
    return std::vector<float>(embd, embd + n_embd);
}
