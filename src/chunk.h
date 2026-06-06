#pragma once

#include <string>
#include <vector>
#include <cstdint>
#include <fstream>

// 把 Chunk 设计为只包含数据的聚合体（值语义）。
// 因为成员 std::string 和 std::vector<float> 本身作为标准库容器，已经自带析构、复制和移动语义。
// 所以，根据 “零法则”，没有必要去写“五法则”内容，编译器生成的逐成员移动版本就足够了。
struct Chunk {
    uint64_t id;
    std::string text;
    std::string metadata;
    std::vector<float> embedding;

    // 【核心接口】：二进制序列化，将对象的聚合数据紧凑地写入磁盘流
    void serialize(std::ofstream& out) const;
    
    // 【核心接口】：二进制反序列化，从磁盘流中解析并返回新的 Chunk 实例
    static Chunk deserialize(std::ifstream& in);
};
