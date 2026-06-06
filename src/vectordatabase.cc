#include "vectordatabase.h"
#include <cmath>
#include <queue>
#include <print>
#include <fstream>
#include <stdexcept>
#include <algorithm>

// 用于保存相似度结果
struct SearchResult {
    float similarity;
    size_t chunk_index;
};


// 因为要维护大小为 K 的最小堆（堆顶是最小的相似度），所以我们让优先级反过来
struct CompareMinHeap {
    bool operator()(const SearchResult& a, const SearchResult& b) const {
        return a.similarity > b.similarity; // 当 a 大于 b 时返回 true，把小的沉到堆顶
    }
};

// 将 VectorDatabase() = default; 的默认实现放置于源文件中，确保头文件纯净。
VectorDatabase::VectorDatabase() = default;

float VectorDatabase::cosineSimilarity(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.empty() || a.size() != b.size()) {
        return 0.0f;
    }
    float dot_product = 0.0f;
    float norm_a = 0.0f;
    float norm_b = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        dot_product += a[i] * b[i];
        norm_a += a[i] * a[i];
        norm_b += b[i] * b[i];
    }
    if (norm_a == 0.0f || norm_b == 0.0f) {
        return 0.0f;
    }
    return dot_product / (std::sqrt(norm_a) * std::sqrt(norm_b));
}

void VectorDatabase::insert(const Chunk& chunk) {
    chunks_.push_back(chunk);
}

void VectorDatabase::insert(const std::vector<Chunk>& batch) {
    chunks_.insert(chunks_.end(), batch.begin(), batch.end());
}

std::vector<Chunk> VectorDatabase::search(const std::vector<float>& query_emb, uint64_t top_k) const {
    if (top_k == 0 || chunks_.empty()) return {};

    // O(n log k) 检索算法：
    // 使用 std::priority_queue 配合自定义比较器 CompareMinHeap 维护一个大小为 top_k 的最小堆
    std::priority_queue<SearchResult, std::vector<SearchResult>, CompareMinHeap> min_heap;

    for (size_t i = 0; i < chunks_.size(); ++i) {
        float sim = cosineSimilarity(query_emb, chunks_[i].embedding);
        
        if (min_heap.size() < top_k) {
            min_heap.push({sim, i});
        } else if (sim > min_heap.top().similarity) {
            // 当新来的相似度比堆顶（目前前 K 个里最小的那个）还要大时，替换掉堆顶
            min_heap.pop();
            min_heap.push({sim, i});
        }
    }

    std::vector<Chunk> results;
    results.reserve(min_heap.size());
    while (!min_heap.empty()) {
        results.push_back(chunks_[min_heap.top().chunk_index]);
        min_heap.pop();
    }
    // 注意：从最小堆里依次弹出的，是“最小到最大”的顺序。我们需要倒序一下变成从大到小
    std::reverse(results.begin(), results.end());
    
    return results;
}

void VectorDatabase::saveToDisk(const std::string& path) const {
    std::ofstream out(path, std::ios::binary);
    if (!out) {
        throw std::runtime_error("Failed to open DB for writing: " + path);
    }
    
    // 将变量地址写入二进制流
    //采用 `reinterpret_cast` 进行安全的指针类型重释
    uint32_t magic = 0x4D524147; // MRAG
    uint32_t version = 1;
    out.write(reinterpret_cast<const char*>(&magic), sizeof(magic));
    out.write(reinterpret_cast<const char*>(&version), sizeof(version));
    
    // 写入数量
    uint64_t count = chunks_.size();
    out.write(reinterpret_cast<const char*>(&count), sizeof(count));
    
    for (const auto& chunk : chunks_) {
        chunk.serialize(out);
    }
}

bool VectorDatabase::loadFromDisk(const std::string& path) {
    std::ifstream in(path, std::ios::binary);
    if (!in) {
        std::println(stderr, "Error: Could not open database file {}", path);
        return false;
    }
    
    uint32_t magic = 0;
    uint32_t version = 0;
    in.read(reinterpret_cast<char*>(&magic), sizeof(magic));
    in.read(reinterpret_cast<char*>(&version), sizeof(version));
    
    if (magic != 0x4D524147) {
        std::println(stderr, "Error: Invalid magic number. Not a valid MRAG DB.");
        return false;
    }
    if (version != 1) {
        std::println(stderr, "Error: Unsupported DB version.");
        return false;
    }
    
    uint64_t count = 0;
    in.read(reinterpret_cast<char*>(&count), sizeof(count));
    
    chunks_.clear();
    chunks_.reserve(count);
    
    for (uint64_t i = 0; i < count; ++i) {
        Chunk c = Chunk::deserialize(in);
        if (in.eof() && i < count - 1) {
            std::println(stderr, "Error: Unexpected EOF.");
            return false;
        }
        /* 这里的局部变量 c（反序列化创建的临时 Chunk）在被存入 chunks_ 后就没有任何用处了。
         将庞大的 text 和 embedding 数据资源直接“接管（窃取所有权）”给目标 vector，
         使得该插入操作的时间复杂度从 O(N) 降低至 O(1)。
         */
        chunks_.push_back(std::move(c));
    }
    
    return true;
}
