---
name: wiki-delete
description: 安全级联删除指定原始资料及其独占来源摘要页，自动保留多源共享的概念/实体页（仅剥离 sources 中的该来源）并清理全库死链。当用户说「删除某篇资料/PDF/源文件」时使用。
---

# wiki-delete：安全级联删除

> **高风险操作**：无论是否处于校准期，删除操作**必须先预览并得到用户明确确认**，严禁直接执行 `--apply` 或手动 `rm` 源文件。

## 执行步骤

1. **运行只读级联删除预览（Dry-run）**
   ```powershell
   $env:PYTHONUTF8 = "1"
   uv run python engine/scripts/wiki_cli.py delete "<raw/sources/目标文件>" --json
   ```

2. **向用户清晰展示影响范围**
   - 保存本次预览的 `plan_hash`。若 `source_exists` 为假，停止并核对路径。
   - 展示 `protected_pages` 中带人工围栏的独占摘要页。保留这些页面和批注，移除失效来源，标记为 `review`。
   - 将永久删除的源文件与提取缓存（`target_source`、`extracted_caches_to_delete`）
   - 将删除的独占来源摘要页（`pages_to_delete`）与独占媒体文件（`media_to_delete`）
   - **将保留并剥离来源引用的共享页与共享媒体**（`pages_to_prune_sources`、`media_retained_shared`）
   - 将自动清理死链的页面与数量（`wikilink_cleanups`，通过围栏网关安全修改 AI 区）
   - 若存在原本仅依赖这一个来源的概念/实体页（`single_source_retained_pages`），特别提醒用户确认是否需要一并处理。

3. **获批后执行删除并收尾**
   ```powershell
   uv run python engine/scripts/wiki_cli.py delete "<raw/sources/目标文件>" --apply --expected-plan "<本次预览的 plan_hash>" --json
   ```
   仅在退出码为 0 且 `apply` 为真时执行下面的日志与检查点命令。计划变化时重新预览并确认。
   ```powershell
   uv run python engine/scripts/wiki_cli.py log --action delete --summary "级联删除：<目标文件>" --json
   uv run python engine/scripts/wiki_cli.py checkpoint -m "wiki: cascade delete <文件名>" --json
   ```
   汇报实际删除与更新的页面清单。

4. **中断或恢复冲突**

   普通异常自动尝试回滚。若有未完成记录，暂停删除，用原 Vault 和原运行目录，确认恢复后运行 `uv run python engine/scripts/wiki_cli.py delete --recover --json`。

   - `recovered: true` 表示已恢复原文件。若删除触及检索库，恢复时会修复全文检索，向量按需重新运行 `index` 生成。
   - `cleanup_only: true` 表示操作已经提交或回滚，本次仅清理残留快照。核实目标文件状态后再汇报。
   - 若有人工新修改，保留当前文件和 `delete-pending/` 快照，报告冲突路径并请用户裁决。
