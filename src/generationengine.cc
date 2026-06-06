#include "generationengine.h"
#include <print>
#include <stdexcept>
#include <iostream>
#include <string>


namespace {

// RAII 类：安全管理 llama_batch 资源
class LlamaBatchGuard final {
public:
    llama_batch batch_;

    // 构造即获取资源
    explicit LlamaBatchGuard(size_t n_tokens) {
        batch_ = llama_batch_init(n_tokens, 0, 1);
    }

    // 析构即释放资源（声明为 noexcept 防止异常逃逸）
    ~LlamaBatchGuard() noexcept {
        llama_batch_free(batch_);
    }

    // “一份资源只能有一个清晰的拥有者”，禁止复制
    LlamaBatchGuard(const LlamaBatchGuard&) = delete;
    LlamaBatchGuard& operator=(const LlamaBatchGuard&) = delete;
};

// RAII 类：安全管理 llama_sampler_chain 资源
class LlamaSamplerGuard final {
public:
    llama_sampler* chain_;

    // 构造即获取资源：按照正确的顺序组装采样链
    explicit LlamaSamplerGuard(const AppConfig& config) {
        llama_sampler_chain_params params = llama_sampler_chain_default_params();
        chain_ = llama_sampler_chain_init(params);

        // 顺序插入 sampler，满足生成要求
        llama_sampler_chain_add(chain_, llama_sampler_init_top_k(config.top_k_sampler));
        llama_sampler_chain_add(chain_, llama_sampler_init_top_p(config.top_p, 1));
        llama_sampler_chain_add(chain_, llama_sampler_init_temp(config.temperature));
        // dist 操作，基于前面调整后的分布进行采样
        llama_sampler_chain_add(chain_, llama_sampler_init_dist(1234));
    }

    // 析构即释放资源
    ~LlamaSamplerGuard() noexcept {
        if (chain_ != nullptr) {
            llama_sampler_free(chain_);
        }
    }

    // 同样，遵循严格的所有权语义，禁止任何复制
    LlamaSamplerGuard(const LlamaSamplerGuard&) = delete;
    LlamaSamplerGuard& operator=(const LlamaSamplerGuard&) = delete;
};

} // namespace

GenerationEngine::GenerationEngine(const AppConfig& config) : LlamaModelBase(ModelMode::Generation, config) {}

void GenerationEngine::generateStream(const std::string& query, const std::vector<Chunk>& chunks, const AppConfig& config) {
    // 1. 清空 KV Cache
    llama_memory_clear(llama_get_memory(ctx_), true);

    // 2. 将 chunks 格式化为带出处标注的上下文字符串
    // 对于大对象，使用 const auto& 借用语义，避免深拷贝开销
    std::string context_str;
    for (const auto& c : chunks) {
        context_str += "[" + c.metadata + "]：\n" + c.text + "\n\n";
    }

    // 3. 组装 ChatML 格式的 Prompt
    std::string prompt = 
        "<|im_start|>system\n"
        "你是一个严谨的小说阅读助手。请你【必须并且只能】根据下面提供的[参考上下文]来回答用户的问题。\n"
        "如果上下文中有答案，请详细回答并引用出处；如果上下文中没有提到相关信息，请直接回答'根据当前片段无法得到'\n"
        "<|im_start|>user\n"
        "[参考上下文]：\n" + context_str +
        "用户问题：" + query + "<|im_end|>\n"
        "<|im_start|>assistant\n";

    // 触发 NRVO，避免对象的不必要拷贝。这里必须开启 parse_special=true 以解析 <|im_start|> 等控制词
    std::vector<llama_token> tokens = tokenize(prompt, true, true);

    uint32_t n_ctx = llama_n_ctx(ctx_);
    if (tokens.size() >= n_ctx) {
        std::println(stderr, "Warning: Prompt exceeds context window ({} >= {}). Skipping inference.", tokens.size(), n_ctx);
        return;
    }

    // 4. Prompt Prefill：使用严格的 RAII 容器管理 llama_batch 内存
    LlamaBatchGuard batch_guard(tokens.size());
    llama_batch& batch = batch_guard.batch_;
    
    for (size_t i = 0; i < tokens.size(); i++) {
        batch.token[batch.n_tokens] = tokens[i];
        batch.pos[batch.n_tokens] = i;
        batch.n_seq_id[batch.n_tokens] = 1;
        batch.seq_id[batch.n_tokens][0] = 0;
        batch.logits[batch.n_tokens] = (i == tokens.size() - 1);
        batch.n_tokens++;
    }

    // 5. 执行 prefill，一旦失败，栈展开能够自动保证 batch 的安全清理
    if (llama_decode(ctx_, batch) != 0) {
        std::println(stderr, "Error: llama_decode failed during prefill. Exiting current inference.");
        return;
    }

    // 6. 初始化受 RAII 保护的采样链 (llama_sampler_chain)
    LlamaSamplerGuard sampler_guard(config);

    // 7. 自回归生成循环
    int32_t current_token = llama_sampler_sample(sampler_guard.chain_, ctx_, -1);
    int n_cur = tokens.size();
    int generated_tokens = 0;

    while (n_cur < n_ctx && generated_tokens < config.max_output_tokens) {
        if (llama_vocab_is_eog(llama_model_get_vocab(model_), current_token)) {
            break;
        }

        // 输出当前生成的 token
        char buf[128];
        int n_chars = llama_token_to_piece(llama_model_get_vocab(model_), current_token, buf, sizeof(buf), 0, false);
        if (n_chars >= 0) {
            std::string piece(buf, n_chars);
            std::print("{}", piece);
            std::cout << std::flush;
        }

        // 清空 batch，只放置下一个新生成的 token
        batch.n_tokens = 0;
        batch.token[batch.n_tokens] = current_token;
        batch.pos[batch.n_tokens] = n_cur;
        batch.n_seq_id[batch.n_tokens] = 1;
        batch.seq_id[batch.n_tokens][0] = 0;
        batch.logits[batch.n_tokens] = true;
        batch.n_tokens++;

        // 再次进行 decode
        if (llama_decode(ctx_, batch) != 0) {
            std::println(stderr, "\nError: llama_decode failed during generation. Exiting loop.");
            break;
        }

        // 使用采样链接续采样
        current_token = llama_sampler_sample(sampler_guard.chain_, ctx_, -1);
        n_cur++;
        generated_tokens++;
    }
    std::println(""); // 回车收尾

    // 8. 方法结束：作用域退出，RAII 机制会自动以构造的反向顺序调用 LlamaSamplerGuard
    //    与 LlamaBatchGuard 的析构函数，保证 llama_sampler_free 和 llama_batch_free 执行，
    //    不存在任何内存泄漏隐患。
}
