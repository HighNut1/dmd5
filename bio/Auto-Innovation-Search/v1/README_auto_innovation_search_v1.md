# Auto-Innovation Search v1

本目录用于一次自动创新探索实验：审计旧实验、提出候选方法、实现 SEC-QEC-CTM、评估安全与 EER，并生成报告。

运行：

```bash
cd /root/autodl-tmp/cui/bio/Auto-Innovation-Search/v1
PYTHONDONTWRITEBYTECODE=1 python run_auto_innovation_search_v1.py
```

输入资源包括 baseline train/test embeddings、Final-D4 CTM 资源、profile cache、旧实验 decision reports 和 quality tables。旧目录只读，本目录写入 configs/cache/candidates/results/plots/reports。

本阶段默认 no-training/template-level/score-level；没有训练模型，没有修改 hard binary。解读时优先看 `results/best_auto_candidate.json`、`results/auto_innovation_decision_report.json` 和 `reports/auto_innovation_search_v1_report.md`。
