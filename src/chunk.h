// 数据结构模块
// 序列化与反序列化，生成.db文件
#pragma once

#include <string>
#include <vector>
#include <cstdint>
#include <fstream>

// 通用二进制读写工具：把一个定长类型(整数等)原样写进/读出文件流。
// 用函数模板把重复的 reinterpret_cast<char*>(&x), sizeof(x) 收成一处，减少重复
template <typename T>
void writePod(std::ofstream &out, const T &value)
{
    out.write(reinterpret_cast<const char *>(&value), sizeof(T));
}

template <typename T>
void readPod(std::ifstream &in, T &value)
{
    in.read(reinterpret_cast<char *>(&value), sizeof(T));
}

// 纯数据结构，成员都是 STL 容器，拷贝和移动交给编译器自动生成就够了
struct Chunk
{
    uint64_t id{};
    std::string text;
    std::string metadata;
    std::vector<float> embedding;

    // 二进制写进文件流
    void serialize(std::ofstream &out) const;
    // 从文件流读出一个 Chunk
    static Chunk deserialize(std::ifstream &in);
};
