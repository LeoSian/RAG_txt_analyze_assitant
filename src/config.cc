// 配置管理模块
#include "config.h"
#include <nlohmann/json.hpp>
#include <fstream>
#include <print>
// 给nlohmann::json一个别名
using json = nlohmann::json;

// 辅助函数，安全读取 json 值

AppConfig AppConfig::load(const std::string &path)
{
    AppConfig cfg;

    // 利用RAII机制管理文件句柄。
    // std::ifstream 会自动在其析构函数中自动关闭文件，避免资源泄露。
    std::ifstream file(path);

    // 若文件不存在，不报错，全部使用默认值
    if (!file.is_open())
    {
        return cfg;
    }

    try
    {
        json j;
        file >> j;

        if (j.contains("models"))
        {
            if (j["models"].contains("embedding"))
                cfg.emb_model_path = j["models"]["embedding"];
            if (j["models"].contains("generation"))
                cfg.gen_model_path = j["models"]["generation"];
            if (j["models"].contains("n_gpu_layers"))
                cfg.n_gpu_layers = j["models"]["n_gpu_layers"];
        }

        if (j.contains("document"))
        {
            if (j["document"].contains("chunk_size"))
                cfg.chunk_size = j["document"]["chunk_size"];
            if (j["document"].contains("overlap_size"))
                cfg.overlap_size = j["document"]["overlap_size"];
        }

        if (j.contains("retrieval"))
        {
            if (j["retrieval"].contains("top_k"))
                cfg.top_k = j["retrieval"]["top_k"];
        }

        if (j.contains("generation"))
        {
            if (j["generation"].contains("n_ctx"))
                cfg.gen_n_ctx = j["generation"]["n_ctx"];
            if (j["generation"].contains("n_batch"))
                cfg.gen_n_batch = j["generation"]["n_batch"];
            if (j["generation"].contains("n_ubatch"))
                cfg.gen_n_ubatch = j["generation"]["n_ubatch"];
            if (j["generation"].contains("max_output_tokens"))
                cfg.max_output_tokens = j["generation"]["max_output_tokens"];
            if (j["generation"].contains("temperature"))
                cfg.temperature = j["generation"]["temperature"];
            if (j["generation"].contains("top_k"))
                cfg.top_k_sampler = j["generation"]["top_k"];
            if (j["generation"].contains("top_p"))
                cfg.top_p = j["generation"]["top_p"];
        }

        if (j.contains("embedding"))
        {
            if (j["embedding"].contains("n_ctx"))
                cfg.emb_n_ctx = j["embedding"]["n_ctx"];
            if (j["embedding"].contains("n_batch"))
                cfg.emb_n_batch = j["embedding"]["n_batch"];
            if (j["embedding"].contains("n_ubatch"))
                cfg.emb_n_ubatch = j["embedding"]["n_ubatch"];
        }
    }
    catch (const json::parse_error &e)
    {
        std::println(stderr, "config.json 格式有误（如缺少逗号或括号）: {}", e.what());
    }
    catch (const json::type_error &e)
    {
        std::println(stderr, "config.json 字段类型不对（如该填数字却填了字符串）: {}", e.what());
    }
    catch (const std::exception &e)
    {
        // 兜底：其它没预料到的异常也接住，别让程序因为 config 格式问题直接挂掉
        std::println(stderr, "JSON parse error: {}", e.what());
    }

    return cfg;
}
