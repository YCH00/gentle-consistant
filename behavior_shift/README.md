# 论文 5.3 · 固定评分目标的慢快采集行为比较

协议为 `same-goal-behavior-oneshot-v1`。主分析读取 `encoder-crossover-v1` 的正式原始产物。发布 checkpoint、公共 bank、原有评价和原有汇总文件都保留在其原目录。新入口位于仓库根目录的 `behavior_shift/`，与旧运行的实现指纹无关。服务器须保留旧 RUN 对应的原版评估代码及已登记的补丁。

## 从既有逐条数据生成新版结果

将 `behavior_shift/` 放在服务器仓库根目录。以下变量使用上次给出的正式 RUN。输出必须为独立目录。汇总需要 NumPy、matplotlib 和 scikit-learn，不需要启动 MuJoCo 或分配 GPU。

```bash
cd /root/tievnas2/YinCH/GENTLE-consistant
PY=/root/miniconda3/envs/gentle/bin/python
RUN=/root/autodl-tmp/encoder-crossover/main-v1-td3bc-gpu6-srcfix.FvIPBj
OUT="${RUN}.behavior-oneshot-v1"
mkdir -p "$OUT"

CUDA_VISIBLE_DEVICES="" "$PY" -u -m behavior_shift report \
  --run "$RUN" --out "$OUT" > "$OUT/report.log" 2>&1
rc=$?
echo "report 退出码 $rc"
cat "$OUT/coverage.csv"
```

退出码 0 表示所有登记模型的新版原始记录通过检查、报告和图表已写出。退出码 2 表示存在缺项，仍有可用报告文件。其他错误看 `report.log`。出处与缺失键见 `provenance.json`、`models_audit.json`、`bank_audit.json`、`missing.json`、`commands/`。若需先看表，可加 `--no-tsne`，之后用原命令在同一输出目录补全 t-SNE。

## 四格和指标

所有入选 episode 都满足 `context_goal_id == eval_goal_id`。用同一方法和训练种子、任务、采集块、评分 reset 配对 S/F，核对环境评分初态、上下文及条件哈希。每个完整模型 seed 应有 400 个唯一 context、1,200 条 episode、600 个配对。每任务对每格 60 局。

| 表格 | 口径 |
| --- | --- |
| A | 同任务同采集块的慢快原空间距离。各目标等权，除以同模型同 seed 的任务中心距离参照 B。保留原始漂移、B、同行为波动，以及两折、两个方向等权的跨行为十任务检索。B 退化时比值记 NA |
| B | 低目标匹配为 S，高目标匹配为 F。A_L = J_LS − J_LF，A_H = J_HF − J_HS。保存四格绝对回报、两方向、平均 A 和较不利方向。绝对方向差另列 |
| 不确定性 | 逐训练种子保留原值，用样本标准差。Ours 相对各基线的差值和独立样本标准误在 `method_differences.csv`，用作描述性误差。可用种子数逐指标显示 |

`table_A.csv` 和 `table_B.csv` 为宽表，`table_*_by_metric.csv` 同时保留逐种子值。另有逐块漂移 `drift_blocks.csv`、逐 episode 和逐配对回报 `diagonal_episodes.csv`、`paired_returns.csv`、逐 reset 四格 `four_cells.csv`、逐任务表与 `control_pair.csv`。主图 `control_matched_to_mismatched.png` 保留低、高目标分面和原始回报纵轴。t-SNE 每方法每 seed 一次拟合全部 400 个点，保存坐标和配置，同一坐标生成全任务和预定 P3 两张图。正文示意使用 `tsne/<方法>/seed0/P3.png`。常数输入的点在原点重合，并在投影记录标注。机器生成的论文 5.3 修订稿在 `section_5_3_zh.md`，根据已核验的覆盖和数据填数字。

采集模式见 `bank_audit.json`。如果使用 SAC，旧流程在来源任务上闭环运行两个采集器，再在目标任务中重放动作记录真实反馈。如果使用历史离线动作，论文里按离线动作序列重放描述。 `behavior_speed.csv` 和 `manipulation.csv` 分别显示速度分布和已确认的方向性，方向弱的任务对仍在计算中。

## 有缺项时

若某模型已有正式 `binding.json`，但缺少编码归档或少数评分归档，可恢复到 `$OUT/supplement/`。使用原模型和 MuJoCo 后端。对 CUDA 运行，指定与原 binding 相同型号的 GPU 和同版 PyTorch/CUDA。

```bash
export MUJOCO_PY_MJPRO_PATH=/root/.mujoco/mjpro150
export LD_LIBRARY_PATH="$MUJOCO_PY_MJPRO_PATH/bin:${LD_LIBRARY_PATH:-}"
export CUBLAS_WORKSPACE_CONFIG=:4096:8
CUDA_VISIBLE_DEVICES=0 "$PY" -u -m behavior_shift recover \
  --run "$RUN" --out "$OUT" --method UNICORN --seed 2
```

上面的模型和 seed 只是示例，按 `missing.json` 更换。已有合格归档直接复用。缺一份旧四格文件时，补跑其中两个同目标评分单元，已写出的补跑单元可续跑。文件损坏、哈希不符、原正式模型绑定缺失或整个 bank 缺失时，日志会给出失配原因。原绑定缺失的模型可在旧流程先单独通过 smoke 和正式评估，再回到这里汇总。只有种子汇总 CSV 时需要找回正式原始评估目录。补跑结束用原报告命令更新表图。

