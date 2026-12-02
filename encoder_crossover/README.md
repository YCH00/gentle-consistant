# 论文 5.3 · 冻结 encoder 的 Cheetah-Vel 交叉实验

### 六张 GPU 并行评估

在 Linux 上先按下文设置 Python、MuJoCo 环境和发布清单。已有 CPU 版登记目录时，用下面的命令复用登记信息，新目录会重新生成公共 bank 并运行 GPU smoke 和正式评估。

```bash
GPU_RUN="${RUN}-gpu6"
"$PY" -u -m encoder_crossover.schedule --from-run "$RUN" --out "$GPU_RUN" --gpus 0 1 2 3 4 5
```

首次使用当前 GPU 版登记时，也可以直接将 `register --out` 指向 `$GPU_RUN`，随后省略调度命令中的 `--from-run "$RUN"`。每个进程独占一张指定 GPU 进行 encoder/actor 推断，MuJoCo 在 CPU 执行。各卡动态领取方法和 seed，异型卡按 smoke 的 GPU 型号匹配正式任务。公共 bank 只建一份。进度保存在 `scheduler_status.json`，逐任务日志在 `scheduler_logs/`。中断后可对同一 GPU 目录重跑此命令。调度器完成正式评估后退出，统计可单独运行。

本目录在 `exp4_3` 上实现 `encoder-crossover-v1`。执行入口为 `python -m encoder_crossover`。核心 A–E 依次核对发布资源、做校准和真实 smoke、冻结公共 bank、评估冻结模型、独立重算表图。训练和原始采集入口无需运行。

## 1. 服务器准备

将本目录完整复制到服务器的本分支仓库根目录下，或将随交付的 zip 在该根目录解压。也可以通过包含这批文件的 Git 提交部署。源码文件须来自同一版本。以下是历史审计验证过的 Linux 目录布局，迁移过的服务器请替换路径。

```bash
cd /root/tievnas2/YinCH/GENTLE-consistant
export PY=/root/miniconda3/envs/gentle/bin/python
export MUJOCO_PY_MJPRO_PATH=/root/.mujoco/mjpro150
export LD_LIBRARY_PATH="$MUJOCO_PY_MJPRO_PATH/bin:${LD_LIBRARY_PATH:-}"
export MPLBACKEND=Agg
export BASE=/root/tievnas2/YinCH
export EVID="$BASE/shift-diagnostics-v3/smoke/A-20261103T011150Z-15243"
export RUN="$BASE/diagnostics/encoder-crossover-v1/release-01"

"$PY" -m encoder_crossover --help
"$PY" -m unittest -v encoder_crossover.test_protocol
```

历史环境为 Python 3.8.20、Gym 0.17.2、mujoco-py 1.50.1.68、NumPy 1.23.5、PyTorch 2.4.1。沿用发布环境及其方法依赖、MuJoCo 许可、matplotlib。默认使用 CPU 和一个 Torch 计算线程。上面的 unittest 在临时目录运行数值和原生策略接口夹具。设置 `CROSSOVER_FULL_FIXTURE=1` 后，它还会走完整预算、图表和独立复算。正式实验的真实环境验收在下一步进行。

## 2. 登记主表和资源

先对照**实际预发布主表**确定所有方法及选模记录，再执行登记。下面的 shell 数组举例使用主表同时发布两种 Ours、GENTLE、CORRO 的情形。主表还有其他方法时在数组中补全。只发布一种 Ours 时使用该发布行。每行自动展开训练 seed 0、1、2、3。

```bash
METHODS=(Ours-local Ours-global GENTLE CORRO)
# 替换下面两项为真实主表记录和数据暴露说明
RELEASE='填写主表版本、记录位置和 checkpoint 选择规则'
EXPOSURE='填写训练任务、选超参和选模时是否使用了这十个测试任务'

"$PY" -m encoder_crossover register --out "$RUN" --evidence "$EVID" \
  --methods "${METHODS[@]}" --release "$RELEASE" --exposure "$EXPOSURE"

"$PY" -m encoder_crossover audit --out "$RUN"
"$PY" -m json.tool "$RUN/audit.json"
```

- 默认从 `$EVID/models.json` 和 `stage_a_plan.json` 读取位置与指纹。在确认这些行对应本次发布时才能使用默认值。当前模型已更新时，给 `register` 追加 `--models /实际路径/release-models.json --plan /实际路径/release-resources.json`。两个文件沿用历史索引结构，可从旧文件复制后按训练记录更新，避免改动历史证据。训练记录和当前可执行权重的身份由实验执行者确认。历史的 56/64 和旧 smoke 状态只作定位线索。
- 模型索引的 `models[]` 每行有 `method/environment/training_seed/source_root/final_iteration_zero_based`、解析后的 `configuration`、含 `path/sha256` 的 `config_file` 与有序 `checkpoint_files`。GENTLE 类的顺序为同一 run 的最终 encoder、actor。方法名与适配器名不同时，可给行设置 `adapter_kind`，并在 plan 的 `sources` 用发布方法名登记实际源码根。支持的方法族为 GENTLE、Ours-local、Ours-global、CORRO、FOCAL、CSRO、UNICORN-SS、ER-TRL。遇到不兼容的原生结构时，此 run 的 smoke 会记录失败。
- Plan 的 `shared.cheetah-vel` 保存实际任务清单、数据集清单、训练 RMS、准备回执的位置和哈希，以及相应的 `task_payload/preparation_payload`。`reference_root` 和 `source_files` 绑定环境实现与方法源码。换任务清单必须同步登记训练和导出证据，另取 run ID。旧清单的 SHA256 为 `3579b64aa277d1ca4135b8ed5c1cb45ee170abfef7e6c64dd559a677a408ec81`。
- 对历史 GENTLE 类，默认读取 `$EVID/banks/cheetah-vel/legacy_training_normalizer.npz` 和 `normalizer_provenance.json`，与本训练 run 的数据契约、训练文件哈希和顺序证据核对。当前发布 run 保存了自己的 RMS 时，在模型索引行提供 `normalizer_path` 和 `normalizer_provenance` 两条绝对路径。保存型回执写入 `normalizer_sha256` 和该 run 的 `config_sha256`。NPZ 需要 `mean,var,count`。CSRO 使用发布共享 RMS。历史 CORRO 等 raw 方法使用原坐标。
- 两种示范源优先取训练集最慢和最快目标的原 SAC actor，默认读取导出回执中 data_dir 下的 `goal_idx{ID}/actor_step1000000.pkl`。原生采样使用本项目 SAC 配置与 `act(sample=True)`。如果实际采集 epoch 不同，登记时指定 `--donor-step N`。可用 `--data /实际原始数据根目录` 指定文件位置。有一端缺 actor 时，默认两端一起切至 `offline_action_replay`。可显式选择 `--source-mode sac` 或 `--source-mode offline_action_replay`。离线模式需要每端至少 32 条哈希匹配的有序完整轨迹，按固定流无放回分给校准 10、smoke 2、正式 20。
- 独立诊断目录须可写，支持临时文件、同目录硬链接和原子重命名。每个方法每个 seed 会存储逐步数组。可先用一个 smoke 目录的实际大小估计磁盘预算。资源缺失记录在 `audit.json`，公共输入就绪后仍可执行其他模型。单独的 audit 在存在缺项时返回非零；不要用 `audit && all` 来启动剩余就绪模型。

## 3. 执行、恢复、查看结果

```bash
"$PY" -u -m encoder_crossover all --out "$RUN"
"$PY" -m json.tool "$RUN/STATUS.json"
"$PY" -m json.tool "$RUN/paper/coverage.json"
```

长作业可在已有的 tmux 会话或服务器作业系统中运行。上述 `all` 会创建独立方法进程，依次运行校准 → smoke bank → 各就绪模型真实 smoke → formal bank → 通过 smoke 的模型 → report。缺资源或有失败单元时仍保存成功单元，最终返回非零。公共环节失败的原因见 `audit.json` 和 `commands/`。模型运行中的四格失败保存在该 run 的 `failures/`。

恢复采用同一 RUN 重跑上述 `all`。已有 tape、表征和四格按哈希检查，完整单元跳过 rollout。一个四格的四局共同提交，中途退出只需重做该四格。发现不同结果会保留 `.conflict-*` 文件并报错；保留原定块和两份证据排查。更换发布模型、任务、采集方式、代码或预处理时另建 run ID。对于原登记的文件仅临时不可用，恢复原路径的同哈希文件后可继续。原索引连条目也缺失的模型，需要补充发布索引并另行登记。

也可按阶段执行，便于调度不同模型。各运行进程从同一冻结 bank 读取。以下示例在公共校准完成后只运行一个模型。

```bash
"$PY" -m encoder_crossover bank --mode calibration --out "$RUN"
"$PY" -m encoder_crossover bank --mode smoke --out "$RUN"
"$PY" -m encoder_crossover model --mode smoke --method GENTLE --seed 0 --out "$RUN"
"$PY" -m encoder_crossover bank --mode formal --out "$RUN"
"$PY" -m encoder_crossover model --mode formal --method GENTLE --seed 0 --out "$RUN"
"$PY" -m encoder_crossover report --out "$RUN"
```

## 4. 验收账目与读表

| 位置 | 核对内容 |
| --- | --- |
| `registration.json`、`implementation.json`、`tasks.json`、`donors.json`、`seed_map.json`、`commands/` | 发布身份、输入/软件版本、源码哈希、全精度任务与配对、实际来源和各用途随机流、实际命令、耗时和错误 |
| `calibration/bank/calibration.json`、`paper/calibration.csv` | 两个来源各 10 个独立块，实际速度分位数、动作 RMS/饱和、平局、方向相符比例、每对奖励差 RMS。方向检查失败保留该对，写“行为交叉，冲突未证实” |
| `smoke/models/<method>/seedN/complete.json` | 每模型 8 份表征、8 个控制条件、16 局评分。另有自身对照的审计 rollout，同 z 在两个 i 上逐帧一致。算术夹具应给出 ΔL=30、ΔH=20、平均=25 |
| `formal/bank/`、`paper/bank_validation.csv` | 20 块、40 条 tape、400 个 (g,b,k)、80,000 条逻辑转移。每条 tape 的 s/a/s′、初态、步号、速度、物理动作只存一份，各目标分别存真实逐步奖励。每条 tape 都做同任务重复和全部目标复核。确定性重放要求逐元素一致，奖励公式绝对误差上限每步 1e−10 |
| `formal/models/<method>/seedN/` | `embeddings/` 含 400 个 z_repr 和 1,200 个实际 z_ctrl。`episodes/` 的 600 个 NPZ 各存一个完整四格，共 2,400 局。每对每种行为的每格 60 局。四个完整 seed 共 9,600 局 |
| `paper/per_task.csv`、`mechanism.csv`、`retrieval.csv`、`geometry_seed*.csv/png` | 原空间 D0、Dbeh、带符号 excess、分风格 within/Ssep、同块 Dmech，和全局分块两折的十类检索。常数表征得 10%，尺度分母退化留空 |
| `paper/episodes.csv`、`quartets.csv`、`context_returns.csv`、`per_pair.csv`、`control_seed*.csv/png` | 四格绝对回报、双向正确减错配、Gmatch、实际速度、MAE 和控制成本。先匹配四格，再依次平均 reset、块、任务对、行为；训练 seed 单列，跨 seed 给出均值和样本标准差 |
| `paper/diagonal_behavior.csv`、`coverage.json` | 同真实任务慢减快的正确 z 回报、有效数量、缺失键或状态。负差值、单向优势、弱奖励信号均保留 |

例如 P3 的 `eval_goal_id=10,context_goal_id=15` 是低目标行的错配列 LH；低目标差用 LL−LH，高目标差用 HH−HL。每局还按真实 i 核对 `R = −T × MAE_track − Σctrl_cost`。重新执行 `report` 会直接读取已存逐步数据，复算每一局及全部表图。报告只依赖 NumPy、matplotlib 和诊断产物，可在独立机器运行。

## 5. 条件扩展

若表征响应与控制结果分歧，可运行已见任务目标读出。先建独立 seen bank，再逐个完成核心实验的模型运行。每个行为使用独立的 20 条额外轨迹。离线来源总数不足 52 条/行为时会报告缺项。核心结果可照常使用。

```bash
"$PY" -m encoder_crossover bank --mode probe --out "$RUN"
"$PY" -m encoder_crossover probe --method GENTLE --seed 0 --out "$RUN"
```

`probe/models/<method>/seedN/target_readout.json` 包含已见任务留一验证、每折内部标准化、所选岭正则、模型系数、未见慢/快目标等权 MAE、训练目标中位数基线及五对预测变化。只用已见标签选正则。

本入口支持 Cheetah 奖励目标变化。交接文档第 10 节 Walker 真实物理参数、独立 query、动力学预测器及可选控制结果是单独的证据要求。若论文主张未见转移机制泛化，需另行完成该补充；本套 Cheetah 表图可支持的结论限定在奖励变化任务。

