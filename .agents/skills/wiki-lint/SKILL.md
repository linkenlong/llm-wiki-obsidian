---
name: wiki-lint
description: 检查知识库健康、图谱关联或知识缺口时使用。
---

结合 `lint --json` 与 `graph insights --json`，按需加 `--check-duplicates` 查语义重复。分开报告健康问题、质量告警和图谱线索。即使健康也检查告警。结合社区稳定性解读稀疏、桥接和意外关联，避免据此断言缺失事实。

仅索引过期可用 `index` 修复。改双链、元数据或整理孤页，先列建议并获批。修复后 `index`、`log --action lint`、`checkpoint`。
