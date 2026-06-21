#include "mragapp.h"
#include "document.h"
#include "embeddingengine.h"
#include "generationengine.h"
#include <llama.h>
#include <print>
#include <iostream>

// BackendGuard 构造：开 llama 后端(RAII，构造就申请)
MragApp::BackendGuard::BackendGuard()
{
    llama_backend_init();
}

// BackendGuard 析构：关 llama 后端(标 noexcept，析构不抛异常)
MragApp::BackendGuard::~BackendGuard() noexcept
{
    llama_backend_free();
}

// 构造函数：把配置 move 进来接管
MragApp::MragApp(AppConfig cfg) : config_(std::move(cfg)) {}

// 建库主流程：切分 -> 逐块算向量 -> 入库 -> 存盘
void MragApp::buildKnowledgeBase(const std::vector<std::string> &txt_paths, const std::string &db_path)
{
    std::println("开始切分 {} 个文档并构建知识库...", txt_paths.size());

    // 步骤1：把每个文档切成 Chunk
    std::vector<Chunk> all_chunks;
    for (const auto &path : txt_paths)
    {
        std::println("正在处理文档: {}", path);
        std::vector<Chunk> chunks = DocumentProcessor::processNovel(path, config_.chunk_size, config_.overlap_size);
        // 用移动迭代器把这本书的块接到总集合后面，省去一次拷贝
        all_chunks.insert(all_chunks.end(), std::make_move_iterator(chunks.begin()), std::make_move_iterator(chunks.end()));
    }

    // 每本书的 id 都从 1 起，合并后会重号，这里统一重排，保证全局唯一递增
    for (size_t i = 0; i < all_chunks.size(); ++i)
    {
        all_chunks[i].id = i + 1;
    }
    std::println("所有文档切分完毕，共生成 {} 个块。", all_chunks.size());

    EmbeddingEngine emb_engine(config_);
    VectorDatabase vector_db;

    // 步骤2：一块一块算嵌入向量
    for (size_t i = 0; i < all_chunks.size(); ++i)
    {
        all_chunks[i].embedding = emb_engine.generateEmbedding(all_chunks[i].text);
        // 每 10 个打印一次进度，最后一个也打印
        if ((i + 1) % 10 == 0 || i == all_chunks.size() - 1)
        {
            std::println("正在嵌入向量进度: {} / {}", i + 1, all_chunks.size());
        }
    }

    // 步骤3：把所有块移动进数据库(转移所有权，省掉整批拷贝)
    vector_db.insert(std::move(all_chunks));

    // 步骤4：存到硬盘
    vector_db.saveToDisk(db_path);
    std::println("知识库构建完毕，已保存到: {}", db_path);
}

// 工具函数：取前 max_len 字节做预览，按 UTF-8 边界安全截断，不切碎中文
static std::string truncateUtf8(const std::string &text, size_t max_len)
{
    if (text.size() <= max_len)
        return text;
    size_t pos = max_len;
    while (pos > 0 && (static_cast<unsigned char>(text[pos]) & 0xC0) == 0x80)
        --pos;
    return text.substr(0, pos) + "...";
}

// 问答主流程：加载库 -> 循环读问题 -> 嵌入 -> 检索 -> 生成回答
void MragApp::chatLoop(const std::string &db_path)
{
    VectorDatabase vector_db;

    // 步骤1：加载数据库，加载失败就抛异常
    if (!vector_db.loadFromDisk(db_path))
    {
        throw std::runtime_error("无法从该路径加载数据库: " + db_path);
    }
    std::println("> 知识库加载完毕，可以开始提问了！");

    // 模型初始化有点慢，先给个提示，别让用户以为卡住了
    std::println("\n>> 模型初始化中……");

    // 建两个引擎：一个把问题算成向量，一个写答案
    EmbeddingEngine emb_engine(config_);
    GenerationEngine gen_engine(config_);

    std::println(">> 模型初始化完毕！<<");
    std::println();
    std::string query;
    // 步骤2：一直循环读用户的问题
    while (true)
    {
        std::print("> 提问（输入 exit 退出）：");
        std::fflush(stdout); // 让提示符马上显示出来

        if (!std::getline(std::cin, query))
            break;
        if (query == "/exit" || query == "exit")
            break;

        // 配置热重载(加分项)：不重启就换模型/参数
        if (query == "/reload")
        {
            try
            {
                std::println("> 正在重载配置文件并切换模型...");
                config_ = AppConfig::load("config.json");
                // 重新建引擎，旧的靠 RAII 自动析构释放
                emb_engine = EmbeddingEngine(config_);
                gen_engine = GenerationEngine(config_);
                std::println("✅ 配置文件已重新加载，模型成功热切换！");
            }
            catch (const std::exception &e)
            {
                std::println(stderr, "❌ 热切换失败: {}", e.what());
            }
            continue;
        }

        if (query.empty())
            continue;

        // 步骤3：把问题也变成向量
        std::vector<float> query_emb = emb_engine.generateEmbedding(query);
        // 问题向量算失败(空)时，别拿空向量去乱检索，提示一下让用户重试
        if (query_emb.empty())
        {
            std::println("> 暂时无法理解这个问题，请换个说法再试一次。");
            continue;
        }

        // 步骤4：在库里按余弦相似度找最相关的几块
        std::vector<Chunk> retrieved_chunks = vector_db.search(query_emb, config_.top_k);

        // 先把找到的参考来源列出来，附一小段预览，过程透明
        std::println("\n【小助手正在思考...】");
        std::println("> 找到以下参考来源：");
        for (size_t i = 0; i < retrieved_chunks.size(); ++i)
        {
            // 预览里的换行换成空格，方便一行显示
            std::string preview = truncateUtf8(retrieved_chunks[i].text, 80);
            for (auto &ch : preview)
            {
                if (ch == '\n')
                    ch = ' ';
            }
            std::println("  {}. [{}] \"{}\"", i + 1, retrieved_chunks[i].metadata, preview);
        }

        std::print("\n> 小助手回答：\n");
        // 步骤5：让生成引擎照着找到的内容写答案
        gen_engine.generateStream(query, retrieved_chunks, config_);
        std::println("\n (回答完毕)\n");
    }
}
