// 配置管理模块
#pragma once

#include <string>
#include <cstdint>

// 定义结构体APPConfig，用于配置管理
struct AppConfig
{
    // GPU 层数
    uint64_t n_gpu_layers = 99;

    // ⽂档切分
    uint64_t chunk_size = 500;
    uint64_t overlap_size = 50;

    // 检索参数
    uint64_t top_k = 3;

    // ⽣成模型上下⽂
    uint64_t gen_n_ctx = 4096;
    uint64_t gen_n_batch = 4096;
    uint64_t gen_n_ubatch = 512;
    uint64_t max_output_tokens = 512;

    // 嵌入模型上下文
    uint64_t emb_n_ctx = 512;
    uint64_t emb_n_batch = 512;
    uint64_t emb_n_ubatch = 512;

    // 采样参数
    double temperature = 0.7;
    double top_p = 0.9;
    uint32_t top_k_sampler = 40;

    // 模型路径
    std::string emb_model_path = "./models/bge-small-zh-v1.5-f16.gguf";
    std::string gen_model_path = "./models/qwen2.5-1.5b-instruct-q4_k_m.gguf";

    // 静态工厂：不用先建对象就能调。读 config.json；文件不在或读失败就返回一份全默认值的配置
    static AppConfig load(const std::string &path);
};
