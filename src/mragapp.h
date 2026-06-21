#pragma once
#include "config.h"
#include "vectordatabase.h"
#include <string>

class MragApp {
private:
    // 成员按声明顺序构造、逆序析构。把 BackendGuard 放第一个，它就最先 backend_init、最后 backend_free，
    // 正好把后面那些引擎对象包在中间——保证后端比引擎先开、比引擎晚关。
    struct BackendGuard {
        BackendGuard();
        // 析构函数绝不能抛异常，这里用 noexcept 兜底
        ~BackendGuard() noexcept;
        
        // 根据五法则（Rule of Five），管理底层资源的类要明确禁用拷贝
        BackendGuard(const BackendGuard&) = delete;
        BackendGuard& operator=(const BackendGuard&) = delete;
    } backend_guard_;

    // 这里按值存 AppConfig、不存引用：存引用万一原对象没了就成悬空引用了，按值各管各的更稳
    AppConfig config_;

public:
    // 构造函数：初始化 MragApp 并接管配置，通过移动语义转让所有权
    explicit MragApp(AppConfig cfg);

    // 读取并切分多个 TXT，计算大模型嵌入向量并持久化为本地向量数据库文件
    void buildKnowledgeBase(const std::vector<std::string>& txt_paths, const std::string& db_path);
    
    // 交互式问答，根据相关文本块流式生成回答
    void chatLoop(const std::string& db_path);
};
