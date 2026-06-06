#include "chunk.h"
#include <stdexcept>

// 格式规范: id -> text长度+内容 -> metadata长度+内容 -> embedding维度+浮点数组
// 这里涉及向底层二进制文件流写入数据，必须将变量地址强转为裸字节指针。
// 为了保证意图的明确性与代码安全，使用现代 C++ 的 reinterpret_cast。
void Chunk::serialize(std::ofstream& out) const {
    // 写入 id
    out.write(reinterpret_cast<const char*>(&id), sizeof(id));
    
    // 写入 text
    uint64_t text_len = text.size();
    out.write(reinterpret_cast<const char*>(&text_len), sizeof(text_len));
    out.write(text.c_str(), text_len);
    
    // 写入 metadata
    uint64_t meta_len = metadata.size();
    out.write(reinterpret_cast<const char*>(&meta_len), sizeof(meta_len));
    out.write(metadata.c_str(), meta_len);
    
    // 写入 embedding
    uint64_t emb_len = embedding.size();
    out.write(reinterpret_cast<const char*>(&emb_len), sizeof(emb_len));
    if (emb_len > 0) {
        out.write(reinterpret_cast<const char*>(embedding.data()), emb_len * sizeof(float));
    }
}

Chunk Chunk::deserialize(std::ifstream& in) {
    Chunk c;
    
    // 读取 id
    in.read(reinterpret_cast<char*>(&c.id), sizeof(c.id));
    if (in.eof() || !in.good()) {
        return c; // 返回一个空的 chunk 表示结束或失败
    }
    
    // 读取 text
    uint64_t text_len = 0;
    in.read(reinterpret_cast<char*>(&text_len), sizeof(text_len));
    c.text.resize(text_len); 
    in.read(c.text.data(), text_len);
    
    // 读取 metadata
    uint64_t meta_len = 0;
    in.read(reinterpret_cast<char*>(&meta_len), sizeof(meta_len));
    c.metadata.resize(meta_len);
    in.read(c.metadata.data(), meta_len);
    
    // 读取 embedding
    uint64_t emb_len = 0;
    in.read(reinterpret_cast<char*>(&emb_len), sizeof(emb_len));
    c.embedding.resize(emb_len);
    if (emb_len > 0) {
        in.read(reinterpret_cast<char*>(c.embedding.data()), emb_len * sizeof(float));
    }
    
    return c;
}
