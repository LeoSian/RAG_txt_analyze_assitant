#include "config.h"
#include <nlohmann/json.hpp>
#include <fstream>
#include <print>

using json = nlohmann::json;

// 辅助函数，安全读取 json 值

AppConfig AppConfig::load(const std::string& path) {
    AppConfig cfg;
    
    // 利用RAII机制管理文件句柄。
    // 这样，即使后续的 JSON 解析抛出异常，或者函数提前 return，
    // std::ifstream 也会在其析构函数中自动关闭文件，避免资源泄露。
    std::ifstream file(path);
    
    // 若文件不存在，不报错，全部使用默认值
    if (!file.is_open()) {
        return cfg; 
    }

    try {
        json j;
        file >> j;
        
        if (j.contains("models")) {
            if (j["models"].contains("embedding")) cfg.emb_model_path = j["models"]["embedding"];
            if (j["models"].contains("generation")) cfg.gen_model_path = j["models"]["generation"];
            if (j["models"].contains("n_gpu_layers")) cfg.n_gpu_layers = j["models"]["n_gpu_layers"];
        }
        
        if (j.contains("document")) {
            if (j["document"].contains("chunk_size")) cfg.chunk_size = j["document"]["chunk_size"];
            if (j["document"].contains("overlap_size")) cfg.overlap_size = j["document"]["overlap_size"];
        }
        
        if (j.contains("retrieval")) {
            if (j["retrieval"].contains("top_k")) cfg.top_k = j["retrieval"]["top_k"];
        }
        
        if (j.contains("generation")) {
            if (j["generation"].contains("n_ctx")) cfg.gen_n_ctx = j["generation"]["n_ctx"];
            if (j["generation"].contains("n_batch")) cfg.gen_n_batch = j["generation"]["n_batch"];
            if (j["generation"].contains("n_ubatch")) cfg.gen_n_ubatch = j["generation"]["n_ubatch"];
            if (j["generation"].contains("max_output_tokens")) cfg.max_output_tokens = j["generation"]["max_output_tokens"];
            if (j["generation"].contains("temperature")) cfg.temperature = j["generation"]["temperature"];
            if (j["generation"].contains("top_k")) cfg.top_k_sampler = j["generation"]["top_k"];
            if (j["generation"].contains("top_p")) cfg.top_p = j["generation"]["top_p"];
        }
        
        if (j.contains("embedding")) {
            if (j["embedding"].contains("n_ctx")) cfg.emb_n_ctx = j["embedding"]["n_ctx"];
            if (j["embedding"].contains("n_batch")) cfg.emb_n_batch = j["embedding"]["n_batch"];
            if (j["embedding"].contains("n_ubatch")) cfg.emb_n_ubatch = j["embedding"]["n_ubatch"];
        }
        
    } catch (const std::exception& e) {
        // 在此处使用 try-catch 捕获可能的 std::exception (比如类型转换错误等)。
        // 这分离了错误处理与正常逻辑，防止程序因为格式不对的 JSON 直接终止。
        // 这是异常机制优于传统错误代码的一点。
        std::println(stderr, "JSON parse error: {}", e.what());
    }
    
    return cfg;
}
