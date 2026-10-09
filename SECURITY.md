# Security Policy

## Scope

该项目会处理用户文档和外部 LLM 凭据。公开部署前必须把文档内容、索引、日志和 API key 当作敏感数据处理。

## Secrets

- 只通过 `.env` 或部署平台 secret 注入 `LLM_API_KEY`；不得写入源码、README、Docker image 或测试 fixture。
- `.env` 已在 Git 与 Docker build context 中忽略；`.env.example` 只保留空值。
- 如果 key 曾进入 Git commit，即使当前文件已删除，也必须先撤销/轮换 key，并在发布前清理历史或创建无旧历史的新仓库。
- 日志只记录 request ID、doc ID、字符数、耗时和异常类型，不记录 key 或完整文档正文。

## Document Privacy

上传文件保存在 `uploads/`，向量和 chunk 文本保存在 `storage/`。这两个目录不应提交到 Git，也不应使用公开、无鉴权的共享 volume。删除 API 会同时删除上传文件、dense 数据和 BM25 数据；备份副本需要由部署者另行管理。

## Upload Security

- 白名单仅允许 `.pdf`、`.txt`、`.docx`。
- Flask `MAX_CONTENT_LENGTH` 默认限制 20 MB。
- 原始文件名先移除目录部分并经过 `secure_filename`，磁盘文件再加随机前缀。
- 上传目录不作为静态目录，不执行上传内容。
- 扩展名检查不能替代恶意文件扫描；公开服务应增加鉴权、限流、MIME/magic-byte 校验和反恶意软件扫描。

## Path Traversal and File Serving

应用只提供明确的 `/static/<path>` 和根页面。不存在从项目根目录读取任意路径的 catch-all route，因此 `.env`、源码、数据库、索引和日志不会由 Flask 静态路由返回。

## Dependencies and Model Supply Chain

- 定期运行依赖审计（如 `pip-audit`）并关注 PyTorch、Transformers、Chroma、PyMuPDF 与 OpenAI SDK 公告。
- 生产环境应固定经验证的 lock file / image digest；不要加载来源未知的模型权重。
- 模型下载会访问 Hugging Face 等外部服务，受部署网络和相应许可证约束。

## Reporting a Vulnerability

请通过仓库的私密安全报告渠道联系维护者，不要在公开 issue 中附带 API key、私有文档、完整日志或可利用 payload。报告应包含受影响版本、复现步骤、影响和建议修复；维护者应在 7 天内确认收到。
