"""Generate the Chinese paper draft from the verified seed summaries."""
from encoder_crossover.storage import atomic


def markdown_table(rows, methods, metrics, headers):
    lookup = {(r["method"], r["metric"]): r for r in rows}
    lines = [
        "| 方法 | " + " | ".join(headers) + " |",
        "| --- | " + " | ".join(["---:"] * len(metrics)) + " |",
    ]
    for m in methods:
        cells = []
        for metric in metrics:
            r = lookup[m, metric]
            if r["mean"] is None:
                value = "NA"
            elif r["sample_sd"] is None:
                value = f'{r["mean"]:.4f}（n=1）'
            else:
                value = f'{r["mean"]:.4f} ± {r["sample_sd"]:.4f}'
                if r["seeds"] != 4:
                    value += f'（n={r["seeds"]}）'
            cells.append(value)
        lines.append("| " + m + " | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def draft(out, geom, ctrl, coverage, run):
    methods = run.spec["methods"]
    g = ("D_L", "D_H", "D_all", "D_all_over_B")
    c = ("J_LS", "J_LF", "A_L", "J_HF", "J_HS", "A_H")
    modes = {d["mode"] for d in run.donors["donors"].values()}
    collection = (
        "慢、快两种动作序列来自各自 SAC 采集器的闭环交互。" "在未见目标环境中从配对初态重放动作并按该目标记录真实奖励。"
        if modes == {"sac"}
        else "慢、快 context 由各自来源的离线动作序列重放，并按未见目标记录真实奖励。"
    )
    verified_sources = all(v["source_status"] == "hash_verified" for v in run.tapes.values())
    if not verified_sources:
        collection += "部分采集来源目前只有归档回执或指纹核验异常，详见 bank_audit.json。"
    confirmed = [str(r["pair"]) for r in run.behavior_checks if r["directional_conflict"]]
    direction = "实际采集块通过速度方向检查的任务对为 " + ("、".join("P" + x for x in confirmed) or "无") + "。"
    text = f"""## 5.3 更换 context 采集行为后的表征漂移与 one-shot 回报衰减

在 Cheetah-Vel 的十个未见目标上，我们将相对低速和高速目标组成五对。在固定真实目标和采集初态的条件下，分别生成一条慢（S）和一条快（F）的 200 步 context。{collection}{direction}每次只给冻结模型一条 context，使用对应的策略条件从新的配对初态闭环评分，控制过程中固定策略条件。每个 context 对应三个独立评分 reset。

**表 A　策略不变性：固定目标后更换行为，表征移动了多少？** 在同一个目标、同一个采集初态下，先在原始表征空间计算每对慢快 context 的 $\\|z_S-z_F\\|_2$，再分别汇总低、高目标。原始距离保留各编码器自身的尺度。跨方法比较同时报告总体距离与行为内任务中心间距 $B$ 的比值，越小表示行为切换造成的偏移相对越小。

{markdown_table(geom, methods, g, ("低目标 z 偏移", "高目标 z 偏移", "总体 z 偏移", "总体偏移 / B"))}

**表 B　任务保真性：保持评测目标固定，将匹配 context 换成错配 context 后损失多少回报？** 低目标从慢切到快，高目标从快切到慢。每个方向都用匹配回报减去错配回报，正值为损失，负值为改善。结合错配后的绝对回报解读差值：若两种条件下回报都很低，差值接近零也不足以说明保留了任务信息。

{markdown_table(ctrl, methods, c, ("低目标匹配 S", "低目标错配 F", "低目标损失", "高目标匹配 F", "高目标错配 S", "高目标损失"))}

数值为训练种子均值 ± 样本标准差。每条 context 的三次评分 reset 在训练种子内配对。
"""
    if not all(x["status"] == "complete" for x in coverage):
        text += "\n正式评估仍有缺项，详见 coverage.csv。\n"
    for method in methods:
        panel = out / "tsne" / method / "seed0" / "P3.png"
        if panel.is_file():
            if "t-SNE" not in text:
                text += "\n**同目标慢快配对的 t-SNE 辅图**　每个方法用 seed 0 的全部 400 个表征拟合投影，这里只显示 P3。颜色表示目标，圆点和三角分别表示慢、快 context，细线连接同目标、同初态的一对表征。定量偏移取自表 A 的原始空间。\n"
            text += f"\n![{method}，P3]({panel.relative_to(out).as_posix()})\n"
    atomic(out / "section_5_3_zh.md", lambda f: f.write(text.encode("utf-8")), replace=True)
