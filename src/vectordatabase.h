#pragma once

#include "chunk.h"
#include <vector>
#include <string>

class VectorDatabase {
private:
    std::vector<Chunk> chunks_;
    
    // 计算余弦相似度
    static float cosineSimilarity(const std::vector<float>& a, const std::vector<float>& b);

public:
    // 分离至源文件，防止头文件存在非模板函数体定义
    VectorDatabase();

    // 单条插入
    void insert(const Chunk& chunk);
    // 批量插入
    void insert(const std::vector<Chunk>& batch);
    
    // 采用 O(n log k) 最小堆算法进行相似度检索，返回相关度最高的块
    std::vector<Chunk> search(const std::vector<float>& query_emb, uint64_t top_k) const;
    
    // 序列化到磁盘，包含文件头校验
    void saveToDisk(const std::string& path) const;
    
    // 从磁盘反序列化，失败返回 false
    bool loadFromDisk(const std::string& path);
};
