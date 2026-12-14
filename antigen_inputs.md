# 抗原输入选择（2026-12-14）

本轮 bh1_delta.py 只使用 ADAPT2017 的相对亲和力记录。VH、VL 各一条链，抗原按下表独立输入。不需要表位标注、PDB 或外部 MSA。链数是建模假设，不能据此推断实验中的结合比例。

| 数据 | 实验材料和证据 | 建模输入 |
|---|---|---|
| bh-1 VEGF | [ADAPT2017](https://doi.org/10.1371/journal.pone.0181490) 人 VEGF165 | vegfa165.fasta × 2 |
| bh-1 HER2 | 同一论文的可溶人 HER2 胞外域。计算中从成熟链 Cys489 开始截取 | her2_domain_iv_511_652.fasta × 1。用户指定的 142 aa 近似，起点对应成熟链 489。末端不宣称与原实验或模拟完全一致 |
| 5A12 | [Minot 方法](https://www.research-collection.ethz.ch/bitstream/handle/20.500.11850/664441/thesis_minot.pdf?isAllowed=y&sequence=1#page=71) 和 [VE5-H82Q0 规格](https://www.acrobiosystems.cn/data/ds/VE5-H82Q0.pdf) 对应 VEGF165 | vegfa165.fasta × 2，省略标签及修饰 |
| G6.31 | [Koenig 方法](https://pmc.ncbi.nlm.nih.gov/articles/PMC5278476/) 明确 SPR 用成熟 VEGF 8–109，文库筛选仅注明生物素化 VEGF | vegfa_mature_8_109.fasta × 2 用于匹配的 SPR 记录。与本地 T_7af9039ac76deade 一致。未验证 4275 行派生表的逐行测量来源，不当作全部实测 SPR |
| 4D5、Mason、Mehta | [Minot](https://github.com/LSSI-ETH/meta-learning-for-protein-engineering)、[Mason](https://doi.org/10.1038/s41551-021-00699-9)、[Mehta 数据](https://github.com/oxpig/Tz_her2_affinity_and_beyond)。未核实各批试剂序列边界 | 仅对已确认 4D5/曲妥珠单抗谱系的记录，建议统一采用上述 HER2 142 aa 作为模型近似，不能标注成实测抗原序列 |

仅前两行已接入当前脚本。其他来源是未来输入建议，未混入本轮。对不明谱系的 HER2 抗体不自动套用 Domain IV。
