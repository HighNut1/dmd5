# CTM-chaotic/A

方案 A 只测试 chaos-guided CTM bit selection。

固定主方案：

```text
raw embedding
-> raw binary = sign(raw embedding)
-> raw confidence = abs(raw embedding)
-> CTM G in {512, 768, 1024}
-> confidence-weighted Hamming
```

本目录中的代码不会训练模型，不会修改 raw embedding，不会修改 raw binary，不接入 KC-NCT、KeyEncoder、NeuralChaosBlock，也不实现 confidence selector、confidence gate 或 trainable chaos block。

运行：

```bash
python /root/autodl-tmp/cui/bio/CTM-chaotic/A/run_ctm_chaotic_A.py
```

输出：

```text
/root/autodl-tmp/cui/bio/CTM-chaotic/A/results/ctm_chaotic_A_summary.csv
/root/autodl-tmp/cui/bio/CTM-chaotic/A/results/ctm_chaotic_A_summary.json
```

说明：为了复现当前已确认的 random CTM weighted baseline，weighted distance 使用 `abs(raw_embedding)` 作为信心来源，并沿用既有评估口径对每条样本的 confidence 做均值归一后再应用 `confidence_power=2.0`。这不会改变 raw embedding 或 raw binary；混沌模块只改变 selected bit indices。
