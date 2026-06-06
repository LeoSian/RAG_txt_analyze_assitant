#include "embeddingengine.h"
#include <stdexcept>
#include <iostream>
#include <print>

//将构造函数的实现从头文件分离至此，避免暴露实现细节并防止链接期的重定义错误
EmbeddingEngine::EmbeddingEngine(const AppConfig& config) 
    : LlamaModelBase(ModelMode::Embedding, config) {}

namespace {

// LlamaBatchGuard 类用于安全管理 llama_batch 资源
class LlamaBatchGuard final {
public:
    llama_batch batch_;

    explicit LlamaBatchGuard(size_t n_tokens) {
        batch_ = llama_batch_init(n_tokens, 0, 1);
    }

    ~LlamaBatchGuard() noexcept {
        llama_batch_free(batch_);
    }

    LlamaBatchGuard(const LlamaBatchGuard&) = delete;
    LlamaBatchGuard& operator=(const LlamaBatchGuard&) = delete;
};

} // namespace

std::vector<float> EmbeddingEngine::generateEmbedding(const std::string& text) {
    llama_memory_clear(llama_get_memory(ctx_), true);

    std::vector<llama_token> tokens = tokenize(text, true, false); // 不解析控制词
    if (tokens.empty()) {
        return {}; // 词汇化失败（如非标准编码），安全返回空向量
    }

    uint32_t n_ctx = llama_n_ctx(ctx_);
    if (tokens.size() > n_ctx) {
        std::println(stderr, "Warning: Text too long ({} tokens) for embedding. Truncating to {}.", tokens.size(), n_ctx);
        tokens.resize(n_ctx);
    }

    LlamaBatchGuard bg(tokens.size());
    llama_batch& batch = bg.batch_;

    for (size_t i = 0; i < tokens.size(); i++) {
        batch.token[batch.n_tokens] = tokens[i];
        batch.pos[batch.n_tokens] = i;
        batch.n_seq_id[batch.n_tokens] = 1;
        batch.seq_id[batch.n_tokens][0] = 0;
        batch.logits[batch.n_tokens] = (i == tokens.size() - 1);
        batch.n_tokens++;
    }

    // 若 llama_decode 失败，打印错误并安全返回空向量，而不是直接 crash
    if (llama_decode(ctx_, batch) != 0) {
        std::println(stderr, "Error: llama_decode failed during embedding.");
        return {};
    }

    float* embd = llama_get_embeddings(ctx_);
    if (embd == nullptr) {
        std::println(stderr, "Error: failed to get embeddings.");
        return {};
    }

    int n_embd = llama_model_n_embd(model_);
    return std::vector<float>(embd, embd + n_embd);
}
