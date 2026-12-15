---
name: wiki-ingest
description: 导入 inbox 或指定资料、提炼来源和撰写综合笔记时使用。
---

1. 导入先查 `status --json` 的 `calibration.calibration_mode`。空箱提示放入资料。用 `extract` 提取后读 `extracted_path` 指向的稿件，仅按用户要求选本地 MinerU。先检索相关旧页，核对领域和标签。
2. 依 `recommended_mode` 直接提炼、先梳理再写页或分章节处理。逐项核对指标的分子、分母、阈值和例外，保留定位，标出与旧结论的冲突。仅对文本遗漏的关键图表选页 `--render-pages`，禁止整本转图。
3. 校准期展示摘要、拟建和更新页、标签、双链及冲突，获批前不得归档或写页。与成熟页冲突时保留原结论，记入审阅队列并提醒用户。
4. `archive` 后按返回的 `raw_path` 引用。重复件告知用户，跳过重复归档。只用 `media persist` 保存值得复用的图，紧邻写图说和要点表。
5. 每份资料建来源摘要，按需提炼概念或实体、更新概览。完成导入后依次 `index`、`log --action ingest`（列出改动文件）、`checkpoint`，汇报变更、关联及剩余校准次数。
