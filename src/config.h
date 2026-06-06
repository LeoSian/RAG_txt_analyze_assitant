#pragma once

#include <string>
#include <cstdint>

// 定义结构体APPConfig
struct AppConfig 
{
    // GPU 层数
    uint64_t n_gpu_layers = 99;

    //⽂档切分
    uint64_t chunk_size = 500;
    uint64_t overlap_size = 50;

    //检索参数
    uint64_t top_k = 3;
    
    //⽣成模型上下⽂
    uint64_t gen_n_ctx = 4096;
    uint64_t gen_n_batch = 4096;
    uint64_t gen_n_ubatch = 512;
    uint64_t max_output_tokens = 512;

    //嵌入模型上下文
    uint64_t emb_n_ctx = 512;
    uint64_t emb_n_batch = 512;
    uint64_t emb_n_ubatch = 512;

    // 采样参数
    double temperature = 0.7;
    double top_p = 0.9;
    uint32_t top_k_sampler = 40;
    
    // 模型路径
    std::string emb_model_path = "./models/bge-small-zh-v1.5-f16.gguf";
    std::string gen_model_path = "./models/qwen2.5-7b-instruct-q4_k_m.gguf";

    // 作为静态工厂，读取指定路径下的配置文件。
    // 如果配置不存在或读取失败，则会优雅地返回带有默认备选参数的对象。
    static AppConfig load(const std::string& path);
};
