// ⽂档处理模块
#pragma once

#include "chunk.h"
#include <string>
#include <vector>

class DocumentProcessor
{
public:
    // 接口：读取长篇小说 TXT 文件，执行字符清洗与断句拆分，
    // 并结合指定的块大小与重叠窗口，返回结构化的 Chunk 数组。
    static std::vector<Chunk> processNovel(const std::string &filepath, uint64_t chunk_size, uint64_t overlap_size);

private:
    // 找到合法的 UTF-8 字符边界，避免多字节字符被截断
    static size_t nextUtf8Boundary(const std::string &text, size_t pos);

    // 优先寻找句号、问号、叹号或换行符作为切割点
    static size_t findSentenceBoundary(const std::string &text, size_t start_pos, size_t final_pos);
};
