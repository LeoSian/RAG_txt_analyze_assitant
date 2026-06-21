#include "chunk.h"
#include <stdexcept>

namespace
{
    // 返回输入流里还剩多少字节，用来校验长度字段，
    // 防止用损坏的 .db 里读出的超大长度去 resize导致崩溃
    uint64_t remainingBytes(std::ifstream &in)
    {
        std::streampos cur = in.tellg();
        if (cur < 0)
            return 0;
        in.seekg(0, std::ios::end);
        std::streampos end = in.tellg();
        in.seekg(cur);
        if (end < cur)
            return 0;
        return static_cast<uint64_t>(end - cur);
    }
}

// 格式规范: id -> text长度+内容 -> metadata长度+内容 -> embedding维度+浮点数组

// 二进制读写要把变量地址当字节指针用，所以这里用 reinterpret_cast 转一下

// 序列化，生成向量文件.db
void Chunk::serialize(std::ofstream &out) const
{
    // 写入 id
    writePod(out, id);

    // 写入 text
    uint64_t text_len = text.size();
    writePod(out, text_len);           // 长度
    out.write(text.c_str(), text_len); // 内容

    // 写入 metadata
    uint64_t meta_len = metadata.size();
    writePod(out, meta_len);
    out.write(metadata.c_str(), meta_len);

    // 写入 embedding
    uint64_t emb_len = embedding.size();
    writePod(out, emb_len);
    if (emb_len > 0)
    {
        // 这是一整段 float 数组，按整块写(不是单个定长值，所以不走 writePod)
        out.write(reinterpret_cast<const char *>(embedding.data()), emb_len * sizeof(float));
    }
}

// 反序列化，读取.db文件
Chunk Chunk::deserialize(std::ifstream &in)
{
    // 无初始化列表、无构造函数，默认初始化
    Chunk c;

    // 读取 id
    readPod(in, c.id);
    if (in.eof() || !in.good())
    {
        return c; // 返回一个空的 chunk 表示结束或失败
    }

    // 读取 text
    uint64_t text_len = 0;
    readPod(in, text_len);
    // 长度不合理(超过文件剩余字节)就停，避免用损坏数据 resize 崩溃
    if (!in.good() || text_len > remainingBytes(in))
        return c;
    c.text.resize(text_len);
    in.read(c.text.data(), text_len);

    // 读取 metadata
    uint64_t meta_len = 0;
    readPod(in, meta_len);
    if (!in.good() || meta_len > remainingBytes(in))
        return c;
    c.metadata.resize(meta_len);
    in.read(c.metadata.data(), meta_len);

    // 读取 embedding
    uint64_t emb_len = 0;
    readPod(in, emb_len);
    // 每个 float 占 sizeof(float) 字节，这里同样防止 emb_len 过大
    if (!in.good() || emb_len > remainingBytes(in) / sizeof(float))
        return c;
    c.embedding.resize(emb_len);
    if (emb_len > 0)
    {
        in.read(reinterpret_cast<char *>(c.embedding.data()), emb_len * sizeof(float));
    }

    return c;
}
