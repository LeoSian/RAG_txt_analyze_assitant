#include "generationengine.h"
#include <print>
#include <stdexcept>
#include <iostream>
#include <string>
#include <algorithm>

// 匿名命名空间：把这两个守卫类只留在本文件用，避免和别处同名撞车。
// （更优做法：LlamaBatchGuard 与 embeddingengine.cc 里那份重复，本可抽公共头去重；这里为贴合作业 6.1 文件结构各留一份）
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

    // 采样器守卫：构造时按顺序搭好采样链，析构时释放(RAII)
    class LlamaSamplerGuard final
    {
    public:
        llama_sampler *chain_;

        // 构造：按 top_k -> top_p -> temperature -> dist 顺序加，顺序不能反
        explicit LlamaSamplerGuard(const AppConfig &config)
        {
            llama_sampler_chain_params params = llama_sampler_chain_default_params();
            chain_ = llama_sampler_chain_init(params);

            // 重复惩罚：压制模型反复复读同一段。放在最前(先按最近历史调整 logits)，
            // 不改变后面 top_k -> top_p -> temperature -> dist 的相对顺序，符合作业要求
            llama_sampler_chain_add(chain_, llama_sampler_init_penalties(256, 1.3f, 0.0f, 0.0f));
            llama_sampler_chain_add(chain_, llama_sampler_init_top_k(config.top_k_sampler));
            llama_sampler_chain_add(chain_, llama_sampler_init_top_p(config.top_p, 1));
            llama_sampler_chain_add(chain_, llama_sampler_init_temp(config.temperature));
            // 最后用 dist 在前面调好的概率分布上随机采一个
            llama_sampler_chain_add(chain_, llama_sampler_init_dist(1234));
        }

        // 析构：释放采样链
        ~LlamaSamplerGuard() noexcept
        {
            if (chain_ != nullptr)
            {
                llama_sampler_free(chain_);
            }
        }

        // 同样禁止复制
        LlamaSamplerGuard(const LlamaSamplerGuard &) = delete;
        LlamaSamplerGuard &operator=(const LlamaSamplerGuard &) = delete;
    };

} // namespace

// 构造函数：按“生成模式”启动引擎（让基类去加载生成模型、建好上下文）
GenerationEngine::GenerationEngine(const AppConfig &config) : LlamaModelBase(ModelMode::Generation, config) {}

void GenerationEngine::generateStream(const std::string &query, const std::vector<Chunk> &chunks, const AppConfig &config)
{
    // 1. 清空 KV 缓存，免得上一次问答的内容串进这次
    llama_memory_clear(llama_get_memory(ctx_), true);

    // 2. 把检索到的块拼成带出处的上下文文本
    std::string context_str;
    for (const auto &c : chunks)
    {
        context_str += "[" + c.metadata + "]：\n" + c.text + "\n\n";
    }

    // 3. 拼成 ChatML 提示词：system 交代规则(只依据上下文回答、引用出处、没有就答"无法得知")，user 放上下文+问题
    std::string prompt =
        "<|im_start|>system\n"
        "你是一个严谨的小说阅读助手。请只依据下面提供的[参考上下文]来回答用户的问题。\n"
        "回答要求：先用简洁、准确的话直接给出答案，并标注出处章节；如果原文里还有值得补充的相关细节，"
        "可以再用一句\"备注：……\"简要说明，没有可补充的就不要写备注；"
        "只回答当前这一个问题，答完立即结束，不要罗列多余的参考资料、也不要自己另外提问；"
        "如果上下文中没有提到相关信息，就只回答\"根据当前片段无法得知\"，绝不编造。<|im_end|>\n"
        "<|im_start|>user\n"
        "[参考上下文]：\n" +
        context_str +
        "问题：" + query + "<|im_end|>\n"
                           "<|im_start|>assistant\n";

    // 中文场景下有的 llama 版本 parse_special=true 会抛异常，这里用 false 更稳
    std::vector<llama_token> tokens = tokenize(prompt, true, false);
    if (tokens.empty())
    {
        std::print("（抱歉，内部词法解析失败，请尝试重新提问）\n");
        return;
    }

    uint32_t n_ctx = llama_n_ctx(ctx_);
    // 提示词太长、超出上下文窗口，就警告并跳过这次
    if (tokens.size() >= n_ctx)
    {
        std::println(stderr, "Warning: Prompt exceeds context window ({} >= {}). Skipping inference.", tokens.size(), n_ctx);
        return;
    }

    // 4. Prefill：把整条提示词装进 batch，只给最后一个 token 开 logits
    LlamaBatchGuard batch_guard(tokens.size());
    llama_batch &batch = batch_guard.batch_;

    for (size_t i = 0; i < tokens.size(); i++)
    {
        batch.token[batch.n_tokens] = tokens[i];
        batch.pos[batch.n_tokens] = i;
        batch.n_seq_id[batch.n_tokens] = 1;
        batch.seq_id[batch.n_tokens][0] = 0;
        batch.logits[batch.n_tokens] = (i == tokens.size() - 1);
        batch.n_tokens++;
    }

    // 5. 跑一次 decode，完成 prefill
    if (llama_decode(ctx_, batch) != 0)
    {
        std::println(stderr, "Error: llama_decode failed during prefill. Exiting current inference.");
        return;
    }

    // 6. 建好采样链(RAII 管理，出作用域自动释放)
    LlamaSamplerGuard sampler_guard(config);

    // 7. 自回归循环：一个字一个字地往外生成
    int32_t current_token = llama_sampler_sample(sampler_guard.chain_, ctx_, -1);
    int n_cur = tokens.size();
    int generated_tokens = 0;

    // holdback 缓冲：模型会一个字一个字吐结束词 <|im_end|>，直接打印会漏到屏幕上
    // 所以先把"可能是结束词前缀"的字符暂存起来，确认安全了再打印
    const std::string end_marker = "<|im_end|>";
    std::string holdback;

    while (n_cur < n_ctx && generated_tokens < config.max_output_tokens)
    {
        // 遇到结束标记(EOG)就停下
        if (llama_vocab_is_eog(llama_model_get_vocab(model_), current_token))
        {
            break;
        }

        // 把当前 token 转成文字
        char buf[128];
        int n_chars = llama_token_to_piece(llama_model_get_vocab(model_), current_token, buf, sizeof(buf), 0, false);
        if (n_chars > 0)
        {
            std::string piece(buf, n_chars);

            // 和缓冲区拼在一起再判断
            std::string combined = holdback + piece;
            holdback.clear();

            // 已经出现结束词(含 <|im_end|> 以及模型偶尔写歪的变体如 |<im_end>)：只打印它前面的正文，然后停
            size_t end_pos = combined.find("im_end");
            if (end_pos != std::string::npos)
            {
                // 往前吃掉紧挨着的 < 和 | ，把各种变体的标记都干净切掉
                while (end_pos > 0 && (combined[end_pos - 1] == '<' || combined[end_pos - 1] == '|'))
                    --end_pos;
                if (end_pos > 0)
                {
                    std::print("{}", combined.substr(0, end_pos));
                    std::fflush(stdout);
                }
                break;
            }

            // 看结尾是不是正好是结束词的某个前缀，是就先存着别打印(结束词可能正一个字一个字冒出来)
            size_t safe_len = combined.size();
            size_t max_check = std::min(combined.size(), end_marker.size() - 1);
            for (size_t plen = max_check; plen >= 1; --plen)
            {
                if (combined.size() >= plen &&
                    combined.substr(combined.size() - plen) == end_marker.substr(0, plen))
                {
                    holdback = combined.substr(combined.size() - plen);
                    safe_len = combined.size() - plen;
                    break;
                }
            }

            // 打印确认安全的那部分
            if (safe_len > 0 && safe_len <= combined.size())
            {
                std::print("{}", combined.substr(0, safe_len));
                std::fflush(stdout);
            }
        }

        // 清空 batch，只放刚生成的这个 token，喂回去算下一个
        batch.n_tokens = 0;
        batch.token[batch.n_tokens] = current_token;
        batch.pos[batch.n_tokens] = n_cur;
        batch.n_seq_id[batch.n_tokens] = 1;
        batch.seq_id[batch.n_tokens][0] = 0;
        batch.logits[batch.n_tokens] = true;
        batch.n_tokens++;

        if (llama_decode(ctx_, batch) != 0)
        {
            std::println(stderr, "\nError: llama_decode failed during generation. Exiting loop.");
            break;
        }

        // 采样下一个 token
        current_token = llama_sampler_sample(sampler_guard.chain_, ctx_, -1);
        n_cur++;
        generated_tokens++;
    }
    std::println("");

    // 8. batch 和 sampler 都由 RAII 守卫自动释放，这里不用手动清
}
