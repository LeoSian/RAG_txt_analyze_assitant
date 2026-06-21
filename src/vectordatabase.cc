#include "vectordatabase.h"
#include <cmath>
#include <queue>
#include <print>
#include <fstream>
#include <stdexcept>
#include <algorithm>
#include <iterator>

// 用于保存相似度结果
struct SearchResult
{
    float similarity;
    size_t chunk_index;
};

// C++ 的 priority_queue 默认是大顶堆（最大的在顶）。因为要维护大小为 K 的最小堆（堆顶是最小的相似度），所以我们让优先级反过来
// 仿函数写排序规则，仿照std：：sort
class CompareMinHeap
{
public:
    bool operator()(const SearchResult &a, const SearchResult &b) const
    {
        return a.similarity > b.similarity; // 当 a 大于 b 时返回 true，把小的沉到堆顶
    }
};

// 默认构造放到 .cc 里实现，头文件只留声明
VectorDatabase::VectorDatabase() = default;

// 余弦相似度。a_norm 是 a(查询向量)的模长，由调用方提前算好传进来——
// 因为检索时查询向量固定不变，模长提到循环外算一次就够，不必每个 chunk 都重算一遍
float VectorDatabase::cosineSimilarity(const std::vector<float> &a, float a_norm, const std::vector<float> &b)
{
    if (a.empty() || a.size() != b.size())
    {
        return 0.0f;
    }
    float dot_product = 0.0f;
    float norm_b = 0.0f;
    for (size_t i = 0; i < a.size(); ++i)
    {
        dot_product += a[i] * b[i];
        norm_b += b[i] * b[i];
    }
    // 保证除数不为0
    if (a_norm == 0.0f || norm_b == 0.0f)
    {
        return 0.0f;
    }
    return dot_product / (a_norm * std::sqrt(norm_b));
}

// 插入函数重载
void VectorDatabase::insert(const Chunk &chunk) // 数组插一个chunk
{
    chunks_.push_back(chunk);
}

void VectorDatabase::insert(const std::vector<Chunk> &batch) // 插多个(拷贝)
{
    chunks_.insert(chunks_.end(), batch.begin(), batch.end());
}

// 移动版：把每个 Chunk 的内容直接搬进来，不拷贝(在模块边界明确转移所有权)
void VectorDatabase::insert(std::vector<Chunk> &&batch)
{
    chunks_.insert(chunks_.end(), std::make_move_iterator(batch.begin()), std::make_move_iterator(batch.end()));
}

std::vector<Chunk> VectorDatabase::search(const std::vector<float> &query_emb, uint64_t top_k) const
{
    if (top_k == 0 || chunks_.empty())
        return {};

    // query 的模长对每个 chunk 都一样，提到循环外只算一次，省得每个 chunk 重复算一遍
    float query_norm = 0.0f;
    for (float v : query_emb)
        query_norm += v * v;
    query_norm = std::sqrt(query_norm);

    // O(n log k) 检索算法：
    // 使用 std::priority_queue 配合自定义比较器 CompareMinHeap 维护一个大小为 top_k 的最小堆
    std::priority_queue<SearchResult, std::vector<SearchResult>, CompareMinHeap> min_heap;

    for (size_t i = 0; i < chunks_.size(); ++i)
    {
        // sim为余弦相似度
        float sim = cosineSimilarity(query_emb, query_norm, chunks_[i].embedding);

        // 如果最小堆数量没满，直接存入。
        if (min_heap.size() < top_k)
        {
            min_heap.push({sim, i});
        }
        else if (sim > min_heap.top().similarity)
        {
            // 当新来的相似度比堆顶（目前前 K 个里最小的那个）还要大时，替换掉堆顶
            min_heap.pop();
            min_heap.push({sim, i});
        }
    }

    std::vector<Chunk> results;
    // 提前占好空间，避免 push_back 反复扩容
    results.reserve(min_heap.size());
    while (!min_heap.empty())
    {
        results.push_back(chunks_[min_heap.top().chunk_index]);
        min_heap.pop();
    }
    // 注意：从最小堆里依次弹出的，是“最小到最大”的顺序。我们需要倒序一下变成从大到小
    std::reverse(results.begin(), results.end());

    return results;
}

// 存盘
void VectorDatabase::saveToDisk(const std::string &path) const
{
    std::ofstream out(path, std::ios::binary);
    if (!out)
    {
        throw std::runtime_error("Failed to open DB for writing: " + path);
    }

    // 将变量地址写入二进制流

    uint32_t magic = 0x4D524147; // MRAG，0x4D524147 就是 "MRAG" 四个字母的 ASCII（M=4D, R=52, A=41, G=47）。放在文件最开头当签名，来判断是不是我的数据库文件
    uint32_t version = 1;
    writePod(out, magic);   // 写魔数
    writePod(out, version); // 写版本号

    // 写入数量
    uint64_t count = chunks_.size();
    writePod(out, count);

    for (const auto &chunk : chunks_)
    {
        chunk.serialize(out);
    }
}

// 读盘
bool VectorDatabase::loadFromDisk(const std::string &path)
{
    std::ifstream in(path, std::ios::binary);
    if (!in)
    {
        std::println(stderr, "Error: Could not open database file {}", path);
        return false;
    }

    uint32_t magic = 0;
    uint32_t version = 0;
    readPod(in, magic);
    readPod(in, version);

    if (magic != 0x4D524147) // 魔数不匹配拒绝读取
    {
        std::println(stderr, "Error: Invalid magic number. Not a valid MRAG DB.");
        return false;
    }
    if (version != 1) // 版本不匹配拒绝读取
    {
        std::println(stderr, "Error: Unsupported DB version.");
        return false;
    }

    uint64_t count = 0;
    readPod(in, count);

    chunks_.clear();
    chunks_.reserve(count);

    for (uint64_t i = 0; i < count; ++i)
    {
        Chunk c = Chunk::deserialize(in);
        if (in.eof() && i < count - 1)
        {
            std::println(stderr, "Error: Unexpected EOF.");
            return false;
        }
        // c 读出来只为入库，move 进去就行
        chunks_.push_back(std::move(c));
    }

    return true;
}
