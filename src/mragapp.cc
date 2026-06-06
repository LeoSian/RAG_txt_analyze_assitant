#include "mragapp.h"
#include "document.h"
#include "embeddingengine.h"
#include "generationengine.h"
#include <llama.h>
#include <print>
#include <iostream>

// 写个空函数把 llama.cpp 底层日志屏蔽掉，不然界面太乱了
static void null_log_callback(ggml_log_level level, const char * text, void * user_data) {
    (void)level;
    (void)text;
    (void)user_data;
}

// 构造即获取资源 (RAII)
MragApp::BackendGuard::BackendGuard() {
    llama_backend_init();
    llama_log_set(null_log_callback, nullptr);
}

// 析构即释放资源，通过栈展开机制保证即使抛异常也能正确释放
MragApp::BackendGuard::~BackendGuard() noexcept {
    llama_backend_free();
}

// 剥离构造函数体到源文件，防止内联依赖。
MragApp::MragApp(AppConfig cfg) : config_(std::move(cfg)) {}

void MragApp::buildKnowledgeBase(const std::vector<std::string>& txt_paths, const std::string& db_path) {
    std::println("开始切分 {} 个文档并构建知识库...", txt_paths.size());
    
    // 步骤1：切分文本
    // 第4章提到，这里的返回值会触发 NRVO 优化，不会有深拷贝浪费
    std::vector<Chunk> all_chunks;
    for (const auto& path : txt_paths) {
        std::println("正在处理文档: {}", path);
        std::vector<Chunk> chunks = DocumentProcessor::processNovel(path, config_.chunk_size, config_.overlap_size);
        // 使用移动迭代器追加到总集合中，避免多余的拷贝（第4章 移动语义提升性能）
        all_chunks.insert(all_chunks.end(), std::make_move_iterator(chunks.begin()), std::make_move_iterator(chunks.end()));
    }
    std::println("所有文档切分完毕，共生成 {} 个块。", all_chunks.size());

    EmbeddingEngine emb_engine(config_);
    VectorDatabase vector_db;

    // 步骤2：逐块计算嵌入向量
    for (size_t i = 0; i < all_chunks.size(); ++i) {
        all_chunks[i].embedding = emb_engine.generateEmbedding(all_chunks[i].text);
        // 每算10个打印一下进度
        if ((i + 1) % 10 == 0 || i == all_chunks.size() - 1) {
            std::println("正在嵌入向量进度: {} / {}", i + 1, all_chunks.size());
        }
    }

    // 步骤3：插入数据库
    vector_db.insert(all_chunks);
    
    // 步骤4：持久化保存到本地硬盘
    vector_db.saveToDisk(db_path);
    std::println("知识库构建完毕，已保存到: {}", db_path);
}

void MragApp::chatLoop(const std::string& db_path) {
    VectorDatabase vector_db;
    
    // 步骤1：加载数据库
    if (!vector_db.loadFromDisk(db_path)) {
        // 如果初始条件（不变式）不成立，直接抛出异常
        throw std::runtime_error("无法从该路径加载数据库: " + db_path);
    }
    std::println("知识库加载完毕，可以开始提问了！(输入 exit 退出)");

    // 初始化两个大模型引擎
    EmbeddingEngine emb_engine(config_);
    GenerationEngine gen_engine(config_);

    std::string query;
    // 步骤2：循环读取问题
    while (true) {
        std::print("\n 提问（输入 exit 退出）：");
        if (!std::getline(std::cin, query)) break;
        if (query == "exit" || query == "quit") break;
        
        // 配置文件热重载功能 (加分项)
        if (query == "/reload") {
            try {
                std::println("正在重载配置文件并切换模型...");
                config_ = AppConfig::load("config.json");
                // 重新实例化，根据 RAII，原有的引擎及其模型资源会被自动析构释放
                emb_engine = EmbeddingEngine(config_);
                gen_engine = GenerationEngine(config_);
                std::println("✅ 配置文件已重新加载，模型成功热切换！");
            } catch (const std::exception& e) {
                std::println(stderr, "❌ 热切换失败: {}", e.what());
            }
            continue;
        }

        if (query.empty()) continue;

        // 步骤3：嵌入问题，将用户提问也变成向量
        std::vector<float> query_emb = emb_engine.generateEmbedding(query);
        
        // 步骤4：检索，从刚加载的数据库里根据余弦相似度找出最相关的前几块内容
        std::vector<Chunk> retrieved_chunks = vector_db.search(query_emb, config_.top_k);

        std::print("\n RAG系统助手回答：\n");
        // 步骤5：生成回答，让大模型根据找出的内容作答
        gen_engine.generateStream(query, retrieved_chunks, config_);

        // 补充输出引用的参考资料
        std::println("\n(回答完毕)");
        std::println("参考来源：");
        for (size_t i = 0; i < retrieved_chunks.size(); ++i) {
            std::println("  - [{}]", retrieved_chunks[i].metadata);
        }
    }
}
