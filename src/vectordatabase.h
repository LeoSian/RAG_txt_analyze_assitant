// 向量数据库模块
#pragma once

#include "chunk.h"
#include <vector>
#include <string>

class VectorDatabase
{
private:
    std::vector<Chunk> chunks_;

    // 计算余弦相似度，越接近1，RAG就判断哪部分内容与这个选题相关。
    static float cosineSimilarity(const std::vector<float> &a, float a_norm, const std::vector<float> &b);

public:
    // 分离至源文件，防止头文件存在非模板函数体定义
    VectorDatabase();
    // 说明：本类是纯数据容器，按零法则默认可拷贝/移动；实际只在局部使用、从不拷贝，
    //       故保持最简。若想防止误拷这个较大的对象，可改成禁拷贝 + 默认移动。

    // 单条插入
    void insert(const Chunk &chunk);
    // 批量插入(拷贝一份进库)
    void insert(const std::vector<Chunk> &batch);
    // 批量插入(移动)：调用方不再用这批数据时用它，直接转移所有权、省掉整批拷贝
    void insert(std::vector<Chunk> &&batch);

    // 采用 O(n log k) 最小堆算法进行相似度检索，返回相关度最高的块
    std::vector<Chunk> search(const std::vector<float> &query_emb, uint64_t top_k) const;

    // 序列化到磁盘，包含文件头校验
    void saveToDisk(const std::string &path) const;

    // 从磁盘反序列化，失败返回 false
    bool loadFromDisk(const std::string &path);
};
