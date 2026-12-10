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


def ranking(rows, key):
    values = [r for r in rows if r["metric"] == key and r["seeds"] == 4]
    values.sort(key=lambda r: r["mean"])
    return "、".join(f'{r["method"]}（{r["mean"]:.4f}）' for r in values)


def draft(out, geom, ctrl, coverage, run):
    methods = run.spec["methods"]
    g = ("D_L_over_B", "D_H_over_B", "D_all_over_B", "cross_retrieval")
    c = ("J_LS", "J_LF", "A_L", "J_HF", "J_HS", "A_H", "A", "worst_direction")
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

**表 A　同任务内的表征漂移。** 对同任务同采集初态的慢快表征计算原空间欧氏距离，以两种行为内的任务中心平均距离 $B$ 归一化。检索使用互斥的两个采集块折，跨行为十任务检索的机会水平为 0.10。

{markdown_table(geom,methods,g,("低目标漂移 / B","高目标漂移 / B","总体漂移 / B","跨行为检索率"))}

**表 B　行为与目标错配的 one-shot 回报衰减。** 回报为未折扣原始回报。低目标的衰减为 $J_{{LS}}-J_{{LF}}$，高目标为 $J_{{HF}}-J_{{HS}}$。$A$ 为两方向等权平均，较不利方向为两者的最大值。正值表示换成错配行为后回报降低。

{markdown_table(ctrl,methods,c,("$J_{LS}$","$J_{LF}$","$A_L$","$J_{HF}$","$J_{HS}$","$A_H$","$A$","较不利方向"))}

表中数值为训练种子均值 ± 样本标准差。三次评分 reset 在同一训练种子内配对。附表给出每个任务对、块、评估 reset 以及训练种子的原值。
"""
    if all(x["status"] == "complete" for x in coverage):
        text += "\n四种子均值由低到高的描述性排序如下。\n"
        geo_rank = ranking(geom, "D_all_over_B")
        a_rank = ranking(ctrl, "A")
        if geo_rank:
            text += f"\n- 总体归一化漂移为 {geo_rank}。\n"
        if a_rank:
            text += f"- 平均有符号回报衰减为 {a_rank}。\n"
        text += "\n归一化漂移结合任务中心分离和跨行为检索率判断。回报衰减结合两个方向及四格绝对回报判断。" "两种行为条件下的回报差也取决于冻结 actor 对 context 的使用程度。\n"
    else:
        text += "\n仍有正式评估缺项。表中保留已核验的种子及覆盖情况，整体方法排序待补跑后更新。\n"
    atomic(out / "section_5_3_zh.md", lambda f: f.write(text.encode("utf-8")), replace=True)
