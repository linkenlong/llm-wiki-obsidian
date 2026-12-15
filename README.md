# 本地纯 Python Obsidian LLM 知识库引擎

一套**零桌面壳、零 Node.js / Rust / 云端 API / MCP 依赖**的本地优先（Local-First）知识库引擎：外层开源仓托管 `engine/` 与 Agent 规范，内层 `vault/` 作为纯 Obsidian Vault 与独立本地 Git 仓运行（`.wiki-runtime/` 与本地模型缓存外置在仓库根目录，不进入 Obsidian Sync，也不污染开源仓库）。

---

## 快速上手（5 步）

1. **克隆仓库并初始化 Python 环境**
   - 需要 `Python 3.12` 与 `uv`（Windows 原生直接运行，无需 WSL）：
     ```powershell
     $env:PYTHONUTF8 = "1"
     uv sync --extra dev
     ```
2. **从通用模板初始化本地个人 Vault（嵌套双仓）**
   - 复制 `vault-template/` 为 `vault/`、复制 `.wiki-vault.json.example` 为 `.wiki-vault.json`，并在 `vault/` 内初始化独立 Git 仓（外层 `.gitignore` 已自动忽略 `/vault/` 与 `.wiki-vault.json`）：
     ```powershell
     Copy-Item -Recurse vault-template vault
     Copy-Item .wiki-vault.json.example .wiki-vault.json
     git -C vault init
     git -C vault add -A
     git -C vault commit -m "chore: initialize personal vault"
     ```
3. **用 Obsidian 与 AI Agent 打开目录**
   - 在 Obsidian 中将 `vault/`（`Open folder as vault` → `<repo>/vault`）作为 Vault 打开，即可使用 `wiki/知识库总控台.base` 与双向链接视图。
   - 在支持 `AGENTS.md` / `.agents/skills/` 的 AI Agent 中打开仓库根目录。
4. **初始化领域与标签体系**
   - 直接编辑 `vault/wiki/SCHEMA.md` 中的 `## 领域` 和 `## 标签体系`（以及 `vault/wiki/PURPOSE.md`），或对 Agent 说：「帮我确定这个知识库的领域和标签体系」。
5. **开始首次摄取**
   - 将 PDF、DOCX、PPTX、XLSX、EPUB/MOBI、图片或 Markdown 放入 `vault/inbox/`，对 Agent 说：「处理 inbox」。

## 首次使用示例（Windows PowerShell）

完成上面的初始化后，可以用一份资料走通摄取、检索和体检：

1. 将资料放入收件箱：
   ```powershell
   Copy-Item "D:\资料\示例.pdf" "vault\inbox\"
   ```
2. 在项目根目录打开支持 `AGENTS.md` 和 `.agents/skills/` 的 Agent，对它说：
   > 处理 inbox

   前 3 次摄取会先给出处理计划；确认后 Agent 才会归档原文、创建知识页并更新索引。
3. 检查处理状态、检索结果和知识库健康情况：
   ```powershell
   $env:PYTHONUTF8 = "1"
   uv run python engine/scripts/wiki_cli.py status --json
   uv run python engine/scripts/wiki_cli.py search "示例主题" --verify auto --json
   uv run python engine/scripts/wiki_cli.py lint --json
   ```

将“示例主题”替换为资料中的实际问题或关键词。`search --verify auto` 会对数值、法条等需要精确核对的内容回查原文；回答时仍应检查结果中的来源证据。

## 首次索引、模型下载与离线使用

- 默认向量模型是 `jinaai/jina-embeddings-v2-base-zh`。依赖安装（`uv sync`）不会下载模型；首次运行带向量的 `index` 或 `search`，且知识库中已有可索引页面时，`fastembed` 才会下载模型文件，因此这一步需要网络。
- 模型缓存默认位于项目根目录下的 `.wiki-runtime/models/`（由 `.wiki-vault.json` 中的 `models_dir` 指定），不在 Obsidian Vault 内。缓存存在后，后续索引和检索会复用本地模型。可通过修改 `models_dir` 或设置 `WIKI_MODELS_DIR` 更改缓存位置。
- 如果当前无法下载模型，可先使用纯文本检索：运行 `uv run python engine/scripts/wiki_cli.py index --no-vector --json`，并在检索时加 `--no-vector`，例如：
  ```powershell
  uv run python engine/scripts/wiki_cli.py search "关键词" --no-vector --json
  ```
  这会跳过向量检索，仅使用 SQLite FTS5 文本检索；联网后去掉 `--no-vector` 再运行 `index`，即可生成向量索引。
- 首次索引后可查看 `index --json` 返回的 `search_index.vector_status`：`ready (...)` 表示向量索引已就绪；`unavailable (...)` 表示向量模型不可用，可先用上述 `--no-vector` 方式检索。

---

## 核心特性与可靠性设计

- **人机协作同页围栏与乐观并发网关（`engine/scripts/page_gateway.py`）**：
  - 支持 `<!-- WIKI:HUMAN-START -->` + `## 人工批注（AI 禁改区）` 直至 EOF 的人工批注保护区（默认 `reject` 策略硬中止越权篡改）与 `yaml_canonical` 哈希并发锁，容忍 Obsidian Properties 重排 YAML 同时精准拦截正文并发冲突及 >50% 异常缩水。
- **7 类本地文档解析与 Caption-First 媒体管理（`engine/scripts/ingest_extract.py`、`media_manager.py`）**：
  - **PDF**：默认 `pymupdf4llm` 毫秒级提取结构化文本，无文本扫描页自动触发本地 **`RapidOCR`（ONNX）**；禁止向 `wiki/media/` 倾倒内嵌散图，`--render-pages` 审阅图仅写入外置运行态 `review-renders/`。
  - **Caption-First 持久化**：确认关键流程图/图表后，通过 `wiki_cli.py media persist` 以 `200 DPI` 自适应裁剪压缩为 `WebP`（300 KB 软告警 / 512 KB 硬上限）、SHA-256 去重并在 `wiki/` 附带结构化图说；支持 `lint` 孤立/超限/无图说媒体校验与 `delete` 级联清理。
  - **Office / 电子书 / 多媒体**：支持 `.docx`、`.pptx`、`.xlsx/.xls/.ods`、`.epub/.mobi`、图片、音视频元数据桩、`.md/.txt/.html` 与 SHA-256 提取缓存。
- **本地混合检索与强制回源核验（`engine/scripts/search_engine.py`、`verify_engine.py`）**：
  - `SQLite FTS5`（内置中英文 + CJK 双字切分 BM25）+ `fastembed`（默认 `jinaai/jina-embeddings-v2-base-zh`，支持 `WIKI_EMBED_MODEL` 覆写）+ RRF 融合 + **4 信号知识图谱 2-hop 扩展**。
  - 对精确数值阈值、公式分子分母、法条与排除条款自动触发二段原文回源核验（`search --verify auto` / `verify`），检测 `wiki/` 与原文漂移并可去重记入 `wiki/review.md`。
- **图谱洞察、安全级联删除与边界防护（`engine/scripts/graph_engine.py`、`lint_engine.py`、`cascade_delete.py`）**：
  - Louvain 社区发现、确定性 `lint`、受限边界的级联删除（仅允许删除 `raw/sources/` 内源文件并预校验受影响页面围栏）、本地 Git 检查点边界隔离。

---

## 如何解读回源核验

`search --scope wiki --verify auto` 按规则触发，`verify` 强制触发。两者最多核对前两张 Wiki 卡片。先读 `verification.status` 和逐页的 `verification.checks`，不能单凭 `drift_detected: false` 判定内容正确。

| 状态 | 含义 |
| --- | --- |
| `conflict` | 检出潜在冲突。请核查原文，可用 `--record-review` 登记 |
| `insufficient_evidence` | 未找到可核对页面、来源路径不明确、缓存缺失或引用页不完整。请补齐证据 |
| `needs_review` | 有提取文本，但规则无法明确判断或存在多段证据。请逐条核对 |
| `no_drift_detected` | 可检查的词项未发现差异，仍需核对上下文 |
| `not_checked` | 本次自动核验未触发 |

汇总按表中先后顺序取优先级最高的状态。来源按 Vault 相对路径匹配，显式页码只使用对应页。同名文件可用 `[raw/sources/版本/文件.pdf#p7]` 区分。规则可识别部分阈值、频率、分子分母和包含关系，无法验证任意公式、否定句或法条语义。核验使用现有提取缓存，请确保其与原件版本一致。

## 页面写入与冲突处理

- 新建时省略 `--expected-hash`。更新前运行 `page read <路径> --json`，将 `canonical_sha256` 传给 `page write <路径> --file <提案> --expected-hash <哈希> --json`。使用 `--lock-mode strict_raw` 时传入 `raw_sha256`。
- 已有页面缺少哈希、待更新页面已删除或保存时发生冲突，CLI 返回 `ConflictError`（退出码 3）。请重新读取并合并修改，勿用新建操作重试已删除页面。文件和标准输入均按 UTF-8 读取，提案须保留人工批注区的原始换行。
- 网关在替换前使用同目录的 `.<文件名>.write.lock` 短暂互斥并复查内容。其他编辑器不受该锁约束，最终复查与替换之间仍可能发生外部写入。若进程异常终止留下锁文件，请先确认没有写入进程，再清理对应的锁文件。

## 缓存更新

- 修改知识页或重新提取资料后运行 `uv run python engine/scripts/wiki_cli.py index --json`。检索只使用模型名、索引文档哈希和维度均匹配的向量。跳过向量更新或模型出错时，已更新的内容仍可通过全文检索找到。恢复后用目标模型再次运行 `index` 即可补齐向量。
- `extract` 按完整 SHA-256、格式和解析配置判断缓存命中。旧稿缺少配置、相关解析包版本或有效 OCR 设置变化、切换 PDF 后端时，下次提取会刷新缓存。默认 `auto` 与 `pymupdf` 等效，单独调整 `--render-pages` 可复用正文。外部模型文件或无法识别版本的工具更新后，可用 `extract --force` 强制重提。

## 常用维护命令

```powershell
$env:PYTHONUTF8 = "1"
uv run python engine/scripts/wiki_cli.py status --json
uv run python engine/scripts/wiki_cli.py search "关键词" --verify auto --json
uv run python engine/scripts/wiki_cli.py index --json
uv run python engine/scripts/wiki_cli.py lint --json
uv run python engine/scripts/wiki_cli.py graph insights --json
uv run pytest -v
```

> **可选启用本地 MinerU（针对极复杂数学排版论文）**：仅在需要时执行 `uv sync --extra mineru`，随后使用 `uv run python engine/scripts/wiki_cli.py extract --pdf-backend mineru --json`。
