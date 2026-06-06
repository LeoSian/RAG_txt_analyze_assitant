#pragma once
#include "config.h"
#include "vectordatabase.h"
#include <string>

class MragApp {
private:
    // 对象生命周期中，类对象的成员是“按照声明顺序”进行构造，并“逆序”析构。
    // 所以把 BackendGuard 放在成员列表最前，它就会第一个调用 llama_backend_init，
    // 并在整个 App 销毁时，最后一个被析构调用 llama_backend_free，从而安全包裹后续所有的引擎对象。
    struct BackendGuard {
        BackendGuard();
        // 析构函数绝不能抛异常，这里用 noexcept 兜底
        ~BackendGuard() noexcept;
        
        // 根据五法则（Rule of Five），管理底层资源的类要明确禁用拷贝
        BackendGuard(const BackendGuard&) = delete;
        BackendGuard& operator=(const BackendGuard&) = delete;
    } backend_guard_;

    // 引用类型只是“借用”，如果原对象被销毁就会变成危险的悬空指针/引用。
    // 所以这里按值（Value Type）存储 AppConfig，确保对象各自独立，互不影响。
    AppConfig config_;

public:
    // 构造函数：初始化 MragApp 并接管配置，通过移动语义转让所有权
    explicit MragApp(AppConfig cfg);

    // 读取并切分多个 TXT，计算大模型嵌入向量并持久化为本地向量数据库文件
    void buildKnowledgeBase(const std::vector<std::string>& txt_paths, const std::string& db_path);
    
    // 交互式问答，根据相关文本块流式生成回答
    void chatLoop(const std::string& db_path);
};
