#include "document.h"
#include <fstream>
#include <regex>
#include <stdexcept>
#include <print>

//nextUtf8Boundary ⼯具函数辅助处理保证UTF-8 合法性.
size_t DocumentProcessor::nextUtf8Boundary(const std::string& text, size_t pos) {
    if (pos >= text.size()) return text.size();
    
    // UTF-8 变长编码的延续字节始终形如 10xxxxxx (0x80 到 0xBF)
    // 只要当前字节是延续字节，就向前找，直到找到起始字节
    while (pos > 0 && (text[pos] & 0xC0) == 0x80) {
        --pos;
    }
    return pos;
}

size_t DocumentProcessor::findSentenceBoundary(const std::string& text, size_t start_pos, size_t max_pos) {
    if (text.empty()) return 0;
    if (max_pos > text.size()) max_pos = text.size();
    if (max_pos == 0) return 0;
    
    // 倒序寻找句末标点或换行符
    for (size_t i = max_pos - 1; i > start_pos; --i) {
        if (text[i] == '\n') return i + 1;
        
        // 匹配中文标点：。 (E3 80 82), ！ (EF BC 81), ？ (EF BC 9F)
        // char 强制转换成无符号的 unsigned char，不然遇到中文字符可能会变成负数，导致判断错误
        if (i >= 2) {
            unsigned char c1 = (unsigned char)text[i-2];
            unsigned char c2 = (unsigned char)text[i-1];
            unsigned char c3 = (unsigned char)text[i];
            
            bool is_period = (c1 == 0xE3 && c2 == 0x80 && c3 == 0x82); // 句号
            bool is_exclamation = (c1 == 0xEF && c2 == 0xBC && c3 == 0x81); // 叹号
            bool is_question = (c1 == 0xEF && c2 == 0xBC && c3 == 0x9F); // 问号
            
            if (is_period || is_exclamation || is_question) {
                return i + 1; // 标点符号也是占3个字节的，所以切割点要在标点之后
            }
        }
    }
    // 若找不到理想的标点符号对齐点，则退回到 max_pos 附近的合法 UTF-8 边界
    return nextUtf8Boundary(text, max_pos);
}

std::vector<Chunk> DocumentProcessor::processNovel(const std::string& filepath, uint64_t chunk_size, uint64_t overlap_size) {
    std::ifstream file(filepath);
    if (!file.is_open()) {
        throw std::runtime_error("Failed to open document file: " + filepath);
    }
    
    std::vector<Chunk> chunks;
    // 使用 (章|节|回|卷) 替换 []，防止跨平台字符集解析异常
    std::regex chapter_regex(R"(^(第.{1,20}(章|节|回|卷)|Chapter\s+\d+))");
    
    std::string line;
    std::string current_chapter = "Unknown";
    std::string current_text = "";
    uint64_t current_id = 0;
    
    while (std::getline(file, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back(); // 清除 Windows 换行符
        }
        
        std::smatch match;
        if (std::regex_search(line, match, chapter_regex)) {
            current_chapter = line;
        }
        
        current_text += line + "\n";
        
        // 当积累的文本大于 chunk_size 时，进行切割
        while (current_text.size() >= chunk_size) {
            size_t split_pos = findSentenceBoundary(current_text, overlap_size, chunk_size);
            
            Chunk c;
            c.id = ++current_id;
            c.text = current_text.substr(0, split_pos);
            c.metadata = current_chapter;
            
        
            /* 临时对象 c 是一个局部变量（也是个即将销毁的右值）。
            * 如果直接 chunks.push_back(c); 会触发复制构造函数。
            * 由于 Chunk 内部有一个 std::string（持有一段很长的文本在堆内存上），
            * 复制构造会触发深拷贝，导致分配新内存并产生 O(N) 的性能浪费。
            * 因此，这里显式使用 std::move(c)，将其强制转换为右值引用，
            * 从而匹配并调用 Chunk（或内部 string）的移动构造函数。
            * 移动操作不会申请新资源，而是直接把 c 内部的 data_ 指针“窃取”过来，
            *将 c 的指针置为 nullptr（有效但未指定状态），时间复杂度瞬间从 O(N) 降为 O(1)。
            */
            chunks.push_back(std::move(c));
            
            if (split_pos >= current_text.size()) {
                current_text.clear();
                break;
            }
            
            // overlap 机制：新块保留上一块末尾的 overlap_size 内容
            size_t overlap_start = (split_pos > overlap_size) ? (split_pos - overlap_size) : 0;
            overlap_start = nextUtf8Boundary(current_text, overlap_start);
            
            // 🔥 终极防死循环保护：如果是 GBK 编码且包含大量全角空格（连续 0xA1），
            // nextUtf8Boundary 会误把它们当做 UTF-8 延续字节一路回退到 0。
            if (overlap_start == 0) {
                overlap_start = (split_pos > 0) ? split_pos : chunk_size;
            }
            
            current_text = current_text.substr(overlap_start);
        }
    }
    
    // 残余文本作为一个 Chunk
    if (!current_text.empty() && current_text != "\n") {
        Chunk c;
        c.id = ++current_id;
        c.text = current_text;
        c.metadata = current_chapter;
        chunks.push_back(std::move(c));
    }
    
    return chunks;
}
