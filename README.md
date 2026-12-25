# Generalizable Task Representation Learning for Offline Meta-Reinforcement Learning with Data Limitations
Code for AAAI'24 paper "Generalizable Task Representation Learning for Offline Meta-Reinforcement Learning with Data Limitations".

## Installation

First install [MuJoCo](https://www.roboti.us/index.html). For tasks differ in reward functions (Cheetah, Ant), install MuJoCo150 or plus. Set `LD_LIBRARY_PATH` to point to both the MuJoCo binaries (`/$HOME/.mujoco/mujoco200/bin`) as well as the gpu drivers.

Then create conda environment by:

```bash
conda create -n gentle python=3.8
conda activate gentle
pip install -r requirements.txt
apt-get update
apt-get install -y libosmesa6-dev libosmesa6-dev libgl1-mesa-dev libgl1-mesa-glx libglew-dev patchelf gcc g++ libglfw3 libglfw3-dev
# apt-get install -y libosmesa6-dev libgl1-mesa-dev libgl1-mesa-glx libglew-dev patchelf
# apt-get install -y gcc g++ libglfw3 libglfw3-dev
python -m pip install "pip<24.1"
pip install hydra-core==1.0.7 omegaconf==2.0.6
pip install termcolor cffi lockfile
pip install --no-build-isolation mujoco-py==1.50.1.68
python -m pip install PyOpenGL==3.1.7
python -m pip install -e ./rand_param_envs
```

**For Hopper and Walker environments**, MuJoCo131 is required. Simply install it the same way as MuJoCo200. To switch between different MuJoCo versions:

```bash
cp -r ./pkg/.mujoco ~/
vim ~/.bashrc
source ~/.bashrc

export MUJOCO_PY_MJPRO_PATH=~/.mujoco/mjpro${VERSION_NUM}
export LD_LIBRARY_PATH=$LD_LIBRARY_PATH:~/.mujoco/mjpro${VERSION_NUM}/bin

use_mujoco() {
    case "$1" in
        131|150) ;;
        *)
            echo "用法: use_mujoco 131 或 use_mujoco 150"
            return 1
            ;;
    esac

    local clean_path=""
    local path_item
    local -a path_items

    IFS=':' read -r -a path_items <<< "${LD_LIBRARY_PATH:-}"

    for path_item in "${path_items[@]}"; do
        case "$path_item" in
            "$HOME/.mujoco/mjpro131/bin"|\
            "$HOME/.mujoco/mjpro150/bin"|\
            "$HOME/.mujoco/mjpro/bin"|"")
                ;;
            *)
                clean_path="${clean_path:+$clean_path:}$path_item"
                ;;
        esac
    done

    export VERSION_NUM="$1"
    export MUJOCO_PY_MJPRO_PATH="$HOME/.mujoco/mjpro${VERSION_NUM}"
    export MUJOCO_PY_MJKEY_PATH="$HOME/.mujoco/mjkey.txt"
    export LD_LIBRARY_PATH="$MUJOCO_PY_MJPRO_PATH/bin${clean_path:+:$clean_path}"

    echo "MuJoCo 已切换到 ${VERSION_NUM}"
    echo "MUJOCO_PY_MJPRO_PATH=$MUJOCO_PY_MJPRO_PATH"
}

```

## Data Generation

Example of training behavior policies on multiple tasks:

```bash
python policy_train.py ./configs/ant-dir.json --gpu 0
```

It will run SAC to train a policy on each task, you can modify `self.work_dir` of `Workspace` in `rlkit/torch/sac/pytorch_sac/train.py` to specify the directory to save the trained policies.

Generate trajectories from trained policies:

```bash
python policy_eval.py --config ./configs/ant-dir.json
```

Data will be saved in `self.work_dir/gentle_data/$env_name/$goal_idx{i}`

## Training GENTLE 

Use `configs/<env>.json`
for Global mixing and `configs/<env>-local.json` for Local interpolation.
Hermite configurations live in [configs/40_hermite](configs/40_hermite).
All inherit `configs/default.py`. Keep `algo_params.data_dir` identical across
methods. Pretrain once per environment and seed, then run the experiments
with the same pretrained models.

```bash
python pretrain_dynamics.py ./configs/ant-dir.json
python pretrain_encoder_decoder.py ./configs/ant-dir.json
python train_gentle.py ./configs/ant-dir.json
python train_gentle.py ./configs/ant-dir-local.json
python train_gentle.py ./configs/40_hermite/ant-dir-hermite.json
```

Training logs are written under `./logs/ant-dir/gentle/`. The decoder is frozen
during GENTLE training. Check that the pretrained weights load for each seed.
Each run records `algo_params.virtual_task_generation_mode` in `variant.json`.

Global uses `M=2` draws from all training tasks with replacement and
`beta=1.0` for nonnegative Dirichlet weights. Local uses `M` nearest neighbors
and samples the interpolation fraction uniformly from zero to
`virtual_interpolation_lambda_max`. These are starting values for comparison.
The virtual task count and training schedule match across all three methods.

| Environment | Local M | Local maximum fraction |
| --- | ---: | ---: |
| ant-dir | 2 | 0.20 |
| cheetah-dir | 1 | 0.15 |
| cheetah-vel | 2 | 0.20 |
| hopper-rand-params | 1 | 0.10 |
| point-robot | 1 | 0.20 |
| walker-rand-params | 1 | 0.10 |

### Hermite interpolation

Use `--virtual_task_generation_mode hermite` to override an existing config.
The six Hermite configs inherit the interpolation limits in the table above
and can switch back with `--virtual_task_generation_mode local`.
For a single seed, run

```bash
python train_gentle.py configs/40_hermite/ant-dir-hermite.json --seed_list 0 --gpu 0
```

For each sampling round the frozen decoder evaluates every training task
on the same offline state-action pairs. The distance uses standardized reward
predictions and, for Hopper and Walker, standardized next-state predictions
averaged over coordinates. The sampler draws directed edges uniformly from
the relative neighborhood graph. It interpolates in latent space, scaling
the two tangents by the adjacent feedback distances.

| Key under `algo_params` | Behavior in Hermite mode |
| --- | --- |
| `virtual_hermite_probes_per_task` | Up to 8 pairs per task by default, sampled from the current context. |
| `virtual_hermite_strength` | 1 uses the full cubic curve. Set to 0 for linear interpolation on exactly the same graph. Intermediate values blend both. |
| `virtual_interpolation_lambda_max` | Sample t uniformly from 0 to this limit in [0, 1]. Both edge orientations are available. |
| `virtual_interpolation_max_distance` | Optional cutoff on distance to the closest real latent. Filtering can reduce the sample count. |
| `M`, `beta` | Reserved for other modes. |

At a chain endpoint the tangent follows its only edge. With two tasks
(Cheetah-Dir), this gives linear interpolation. Edges at forks, ambiguous
triangles and edges with excessive tangent corrections also use linear
interpolation. If no distinct feedback pairs exist, this round skips virtual
tasks. Hermite checkpoint export needs the encoder and decoder from the same
iteration.

### Hermite experiments 43–45b

Each preset starts from [40_hermite](configs/40_hermite). Use the same
pretrained weights, seed and task split for a paired comparison.

| Folder under `configs/` | Changes from group 40 |
| --- | --- |
| [43_hermite_replay_tuned](configs/43_hermite_replay_tuned) | Initial virtual replay weight 0.25 for Hopper, Walker and Point-Robot, 0.5 for Cheetah-Vel. Ant-Dir and Cheetah-Dir repeat group 40. |
| [44_hermite_range](configs/44_hermite_range) | Interpolation limit 0.4 for Ant-Dir, Cheetah-Vel and Point-Robot, 0.2 for Hopper and Walker. Cheetah-Dir repeats group 40. |
| [45_hermite_balanced_consistency](configs/45_hermite_balanced_consistency) | Virtual consistency share 1/2, except 1/3 for Cheetah-Dir. Hopper and Walker draw 10 virtual tasks and write up to 4 to replay. |
| [45b_hermite_count_control](configs/45b_hermite_count_control) | Hopper and Walker only. Same as 45 with the original virtual share of 4/14. Compare 40 with 45b for count and 45b with 45 for weighting. |

Run a single seed from the repository root. These presets include their folder
name as `exp_name`. The CLI option `--exp_name` takes precedence. Use a fresh
name for a repeat or an override to avoid reusing the same log directory
(`logs/<env>/gentle/seed<seed>/<exp_name>/`).

```bash
python train_gentle.py configs/43_hermite_replay_tuned/hopper-rand-params-hermite.json --seed_list 0 --gpu 0
python train_gentle.py configs/44_hermite_range/cheetah-vel-hermite.json --seed_list 0 --gpu 0
python train_gentle.py configs/45_hermite_balanced_consistency/walker-rand-params-hermite.json --seed_list 0 --gpu 0
python train_gentle.py configs/45b_hermite_count_control/walker-rand-params-hermite.json --seed_list 0 --gpu 0
python train_gentle.py configs/44_hermite_range/cheetah-vel-hermite.json --seed_list 0 --gpu 0 --virtual_hermite_strength 0 --exp_name 44_rng_linear
```

Under `algo_params`, `consistency_loss_mode=joint` keeps the original MSE over
all tasks. In `balanced` mode, `virtual_consistency_ratio` sets the virtual share
of the two separately averaged MSEs. With no virtual tasks, the full real loss
is used. The outer `consistency_loss_weight` still scales the result.
`virtual_replay_task_limit` defaults to null (all sampled tasks). A positive
limit takes the first tasks in random draw order for buffer insertion only.
It leaves the RL minibatch size and weight schedule unchanged.

Like the existing training losses, these diagnostics in `progress.csv` describe
the first update of each epoch. The two loss columns are unweighted means.

| Metric | Meaning |
| --- | --- |
| `real_consistency_loss`, `virtual_consistency_loss` | MSE of the real and virtual subsets |
| `virtual_consistency_ratio` | Actual virtual share in the consistency objective |
| `num_virtual_tasks`, `num_virtual_transitions_added` | Retained task count and replay insertions in this update |
| `hermite_edge_distance` | Mean decoder feedback distance between sampled endpoints |
| `hermite_fallback_ratio` | Fraction rejected by the branch, ambiguity or numerical checks |
| `hermite_correction_ratio` | Mean distance from the straight interpolation divided by latent edge length |
| `hermite_effective_ratio` | Fraction with relative correction above 1e-6 |

Hermite statistics use only retained samples. Skip rows with zero virtual tasks
when averaging them. A two-task edge can have zero correction and zero fallback.

### Optional late-training schedules

The [tuned Hermite presets](configs/41_hermite_tuned) keep the original global
state sampling and virtual replay schedule. The original presets still use
constant learning rates and TD3+BC coefficients.

| Preset | Linear TD3+BC alpha | Cosine policy LR | Hermite t upper bound |
| --- | --- | --- | --- |
| Hopper | 2.5 to 1.0 over epochs 250–400 | Fixed | 0.20 |
| Walker | Fixed | 0.0003 to 0.00005 over epochs 250–499 | 0.25 |
| Cheetah-Vel | 2.5 to 1.5 over epochs 250–400 | Fixed | 0.20 |

Run one preset from the project root with the same pretrained weights as the baseline.

```bash
python train_gentle.py configs/41_hermite_tuned/hopper-rand-params-hermite.json --seed_list 0 --gpu 0 --exp_name 41_hermite_tuned
python train_gentle.py configs/41_hermite_tuned/walker-rand-params-hermite.json --seed_list 0 --gpu 0 --exp_name 41_hermite_tuned
python train_gentle.py configs/41_hermite_tuned/cheetah-vel-hermite.json --seed_list 0 --gpu 0 --exp_name 41_hermite_tuned
```

For a schedule-only comparison on Hopper or Walker, append
`--virtual_interpolation_lambda_max 0.1` and use a separate experiment name.
For a range-only comparison, use the original Hermite config and override the
upper bound on the command line.

Under `algo_params`, each of `bc_weight`, `policy_lr`, `qf_lr` (both critics)
and `context_lr` (encoder) has independent `_decay_enabled`, `_decay_start_itr`,
`_decay_end_itr` and `_final` settings. All switches default to false.
The initial value is held through the zero-based start epoch. The final value
applies from the end epoch onward. Adjust these epochs if changing the run length.
Lowering `bc_weight` reduces the normalized Q term relative to the BC error.
With any schedule enabled, `progress.csv` and TensorBoard report all four
values with the `_current` suffix.

### Consistency and replay

For consistency training, sample offline states for real and virtual tasks,
compute `a = policy(s, z)`, then `y = decoder(s, a, z)`. Train the encoder with
the mean squared error between `z_hat = encoder(s, a, y)` and the detached
task embedding `z`.

For virtual replay, take the virtual rows of `z_hat` and independently sample
offline transitions. Decode rewards using `decoder(s, a, z_hat)` with the
offline actions. Hopper and Walker also use the decoded next state. The other
environments keep the offline next state. All keep the offline terminal flag
and store `z_hat` as the task label.

Both critics and both actor terms (Q and BC) share the same weighted batch.
As in GENTLE, actor training uses reparameterized actions. The target policy
uses deterministic actions before adding clipped noise. Actor and target
updates start at step zero and repeat every `policy_freq` critic steps.
Real samples have unit weight. Virtual sample weights decay linearly
from the initial value at the start iteration to zero at the end iteration.
Consistency training continues after virtual replay stops.

The logged `virtual_transition_weight_fraction` is `w * V / (R + w * V)`,
where R and V are the actual real and virtual batch counts and w is the
current virtual sample weight. Hopper and Walker start with a smaller share
because their decoder also predicts the next observation.

| Environment | Real | Virtual | Initial weight | Initial share | Start iteration | End iteration |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| ant-dir | 5120 | 512 | 1.0 | 9.09% | 150 | 300 |
| cheetah-dir | 2048 | 256 | 0.8 | 9.09% | 100 | 250 |
| cheetah-vel | 5120 | 512 | 1.0 | 9.09% | 100 | 250 |
| hopper-rand-params | 5120 | 512 | 0.5 | 4.76% | 50 | 200 |
| point-robot | 5120 | 512 | 1.0 | 9.09% | 50 | 200 |
| walker-rand-params | 5120 | 512 | 0.5 | 4.76% | 50 | 200 |

visualize
```
python replot_tsne.py ^
  --real "logs/<env_name>/<algo_name>/seed0/<timestamp>/saved_zs/offline_z_train_itr_499.npy" ^
  --virtual "logs/<env_name>/<algo_name>/seed0/<timestamp>/saved_zs/offline_virtual_z_train_itr_499.npy" ^
  --output "logs/<env_name>/<algo_name>/seed0/<timestamp>/figures/offline_z_train_itr_499_replot.png" ^
  --title "offline_z_train_itr_499" ^
  --tsne-seed 0

python replot_tsne.py --real ./logs/point-robot/gentle/seed0/2026_04_02_20_10_56/saved_zs/offline_z_train_itr_499.npy --virtual ./logs/point-robot/gentle/seed0/2026_04_02_20_10_56/saved_zs/offline_virtual_z_train_itr_499.npy --output ./logs/point-robot/gentle/seed0/2026_04_02_20_10_56/figures/offline_z_train_itr_499_replot.png --title "offline_z_train_itr_499" --tsne-seed 0 


python export_virtual_embeddings.py \
  --log-dir /root/tievnas/YinCH/GENTLE-consistant/logs/point-robot/gentle/seed0/2026_04_02_11_17_00 \
  --epoch 499 \
  --gpu 0

python plot_tb_seed_average.py --root logs/point-robot/gentle --experiment "2026_04_20_12_55_45_batch512"  --all-tags --show-seeds --output-dir figures/point-tobot_batch512_all_tags

```

## Reference

```bash
@inproceedings{gentle,
  author={Renzhe Zhou, Chen-Xiao Gao, Zongzhang Zhang, Yang Yu},
  title={Generalizable Task Representation Learning for Offline Meta-Reinforcement Learning with Data Limitations},
  booktitle={AAAI Conference on Artificial Intelligence (AAAI)},
  year={2024}
}
```

