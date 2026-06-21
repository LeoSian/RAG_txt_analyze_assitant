#include "document.h"
#include <fstream>
#include <regex>
#include <stdexcept>
#include <print>

// nextUtf8Boundary ⼯具函数辅助处理，保证UTF-8 合法性,一定从这句话的开始切
size_t DocumentProcessor::nextUtf8Boundary(const std::string &text, size_t pos)
{
    // 如果 pos 已经超出字符串末尾了，那就别切了，直接返回末尾位置。 防越界
    if (pos >= text.size())
    {
        return text.size();
    }
    // UTF-8 变长编码的延续字节始终形如 10xxxxxx (0x80 到 0xBF),text[pos] & 0xC0 —— 位与，只保留这个字节最高的 2 位。== 0x80 —— 判断最高 2 位是不是 10。是 10说明这个字节是「某个中文字的中间或尾巴」
    // 如果在中间切，只要当前字节是延续字节，就向前找，直到找到起始字节
    while (pos > 0 && (static_cast<unsigned char>(text[pos]) & 0xC0) == 0x80)
    {
        --pos;
    }
    return pos;
}

size_t DocumentProcessor::findSentenceBoundary(const std::string &text, size_t start_pos, size_t final_pos)
{
    if (text.empty())
        return 0;
    if (final_pos > text.size())
        final_pos = text.size();
    if (final_pos == 0)
        return 0;

    // 倒序寻找句末标点或换行符
    for (size_t i = final_pos - 1; i > start_pos; --i)
    {
        // 有换行符就切在换行符后面1个
        if (text[i] == '\n')
            return i + 1;

        // 有标点也切在标点后面一个
        if (i >= 2)
        {
            // char 强制转换成无符号的 unsigned char，不然遇到中文字符可能会变成负数，导致判断错误
            unsigned char c1 = static_cast<unsigned char>(text[i - 2]);
            unsigned char c2 = static_cast<unsigned char>(text[i - 1]);
            unsigned char c3 = static_cast<unsigned char>(text[i]);

            // 匹配中文标点：。 (E3 80 82), ！ (EF BC 81), ？ (EF BC 9F)
            bool is_period = (c1 == 0xE3 && c2 == 0x80 && c3 == 0x82);      // 句号
            bool is_exclamation = (c1 == 0xEF && c2 == 0xBC && c3 == 0x81); // 叹号
            bool is_question = (c1 == 0xEF && c2 == 0xBC && c3 == 0x9F);    // 问号

            if (is_period || is_exclamation || is_question)
            {
                return i + 1; // 标点符号也是占3个字节的，所以切割点要在标点之后
            }
        }
    }
    // 若找不到理想的标点符号对齐点，则退回到 final_pos 附近的合法 UTF-8 边界
    return nextUtf8Boundary(text, final_pos);
}

// 主函数
std::vector<Chunk> DocumentProcessor::processNovel(const std::string &filepath, uint64_t chunk_size, uint64_t overlap_size)
{
    std::ifstream file(filepath);
    if (!file.is_open())
    {
        throw std::runtime_error("Failed to open document file: " + filepath);
    }

    std::vector<Chunk> chunks;
    // 正则识别章节标题：按作业要求的正则，匹配“第…章/节/回/卷”或英文“Chapter 数字”
    std::regex chapter_regex(R"(^(第.*[章节回卷]|Chapter\s+\d+))");

    std::string line;
    std::string current_chapter = "Unknown";
    std::string current_text = "";
    uint64_t current_id = 0;

    while (std::getline(file, line))
    {
        if (!line.empty() && line.back() == '\r')
        {
            line.pop_back(); // 清除 Windows 换行符
        }

        // 用正则去匹配这一行，如果这行长得像章节标题，regex_search 返回 true
        std::smatch match;
        if (std::regex_search(line, match, chapter_regex))
        {
            current_chapter = line;
        }

        current_text += line + "\n";

        // 当积累的文本大于 chunk_size 时，进行切割
        while (current_text.size() >= chunk_size)
        {
            // 算出切割位点
            size_t split_pos = findSentenceBoundary(current_text, overlap_size, chunk_size);

            Chunk c;
            c.id = ++current_id;
            c.text = current_text.substr(0, split_pos);
            c.metadata = current_chapter;

            // c 待会就没用了，move 进去省一次拷贝
            chunks.push_back(std::move(c));

            if (split_pos >= current_text.size())
            {
                current_text.clear();
                break;
            }

            // overlap 机制：新块保留上一块末尾的 overlap_size 内容（overlap_size在配置管理Config.h定义，默认为50字节）
            size_t overlap_start = (split_pos > overlap_size) ? (split_pos - overlap_size) : 0;
            overlap_start = nextUtf8Boundary(current_text, overlap_start); // 让回退的起始位置校正到安全边界

            // 防死循环：GBK 文本可能让边界一路退到开头，这样等于没切，会死循环，这里兜底一下
            if (overlap_start == 0)
            {
                overlap_start = (split_pos > 0) ? split_pos : chunk_size;
            }
            // string的STL规定的子串提取方法，默认第二个参数为npos
            current_text = current_text.substr(overlap_start);
        }
    }

    // 残余文本作为一个 Chunk，残存文本的判断标准是是否大于chunk_size
    if (!current_text.empty() && current_text != "\n")
    {
        Chunk c;
        c.id = ++current_id;
        c.text = current_text;
        c.metadata = current_chapter;
        chunks.push_back(std::move(c));
    }

    return chunks;
}
