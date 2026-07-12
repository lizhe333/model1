# Model1：Wan Video-DiT 到 VLA-Adapter 动作策略

`model1` 是当前项目里第一条正式的 Wan-to-action 模型线。它和前面的验证性实验记录隔离开，采用更接近 VLA-Adapter 的命名和目录结构：模型、动作头、数据、训练、指标、产物写入各自分层。

## 我们现在的约定

- `4096` / `8192` window 只属于 warmup 或 sanity scale，不是最终训练。
- 正式训练入口必须使用 full cached LIBERO 数据，而不是小 subset。
- 离线 action prediction 训练完成后，还必须做 full-horizon / closed-loop 评估，才能讨论真机迁移。
- LoRA 是增强项和 ablation，不是第一版主贡献。

## 方法概览

```text
Wan Video-DiT token states
  -> WanVLAFeatureAdapter
  -> VLA-Adapter multi-layer hidden-state contract
  -> L1RegressionActionHead.predict_action()
  -> normalized LIBERO action chunk [B, 8, 7]
```

这一版的主线是 frozen bridge：冻结 Wan Video-DiT，只训练从 Wan hidden states 到 VLA-Adapter action head 输入格式的适配器和动作预测头。

## 当前可用数据规模

当前本地 cached LIBERO latents：

- `libero_spatial`：15,756 windows
- `libero_object`：18,814 windows
- `libero_goal`：14,180 windows
- `libero_10` / Long：19,179 windows
- 合计：67,929 windows

`model1` 现在支持单 suite 全量训练，也支持四个 suite 混合全量训练。

full-train 配置会设置 `retain_raw_tokens: false`：Wan token 标准化后不再常驻保存 raw token，避免 all-suites 训练时额外占用约 240GB CPU 内存。当前路径仍然会预提取 Wan token 到 CPU 张量后训练；这保持了和 warmup 版最直接的继承关系，但如果后续 all-suites 出现内存压力，下一步应改成磁盘分块 feature cache。

## 目录结构

- `models.py`：`WanVLAFeatureAdapter`、`WanVLAAdapterPolicy`、pooled baseline 和 policy factory。
- `action_heads.py`：加载 VLA-Adapter 原生 `L1RegressionActionHead`。
- `datasets.py`：支持 `sample_count: "all"`、多 `data_roots`、多 `raw_hdf5_roots`。
- `training.py`：masked loss、train/eval/predict loop。
- `metrics.py`：动作预测指标和 acceptance checks。
- `artifacts.py`：环境快照、manifest、checkpoint、报告写入。
- `lora.py` / `lora_training.py`：可选 Wan-LoRA 增强。
- `train.py`：frozen bridge 训练入口。
- `train_lora.py`：可选 LoRA 训练入口。
- `configs/`：model1 的正式配置。

## 正式大规模训练

优先启动四个 LIBERO suite 的混合全量训练：

```bash
cd /home/lizhe/data/I-003_fast_video_dit_to_wam
bash model1/scripts/run_full_train_libero_all.sh
```

等价完整命令：

```bash
conda run -n fastwam-debug env PYTHONNOUSERSITE=1 \
  PYTHONPATH=/home/lizhe/data/I-003_fast_video_dit_to_wam:/home/lizhe/data/I-003_fast_video_dit_to_wam/src:/data/users/lizhe/FastWAM/src \
  DIFFSYNTH_MODEL_BASE_PATH=/data/public/models/FastWAM/checkpoints \
  DIFFSYNTH_SKIP_DOWNLOAD=true \
  python -m model1.train \
    --config model1/configs/full_train_libero_all.json \
    --output runs/I-003/model1/full_train_libero_all
```

如果先希望降低风险，可先跑 Spatial 全量训练：

```bash
bash model1/scripts/run_full_train_libero_spatial.sh
```

## Warmup / 验证尺度入口

以下入口只用于快速验证代码路径，不应作为最终结果汇报：

```bash
bash model1/scripts/run_frozen_bridge_8192.sh
```

它对应的是 8,192 个 `libero_spatial` cached windows。

## 可选 LoRA 后续训练

在 frozen bridge checkpoint 存在之后，可以启动 LoRA 增强：

```bash
cd /home/lizhe/data/I-003_fast_video_dit_to_wam
bash model1/scripts/run_lora_rank8_from_frozen_4096.sh
```

LoRA 目前是增强项和 ablation，不建议把它写成第一版主贡献。

## 后台运行

如果希望断开本地连接后服务器继续训练，使用 tmux 启动正式全量训练：

```bash
tmux new-session -d -s i003-model1-full-libero-all "cd /home/lizhe/data/I-003_fast_video_dit_to_wam && bash model1/scripts/run_full_train_libero_all.sh"
```

查看进度：

```bash
tmux capture-pane -pt i003-model1-full-libero-all -S -80
```

## 主要输出

每次训练会写入：

```text
runs/I-003/model1/<run_name>/
```

正式混合全量训练默认写入：

```text
runs/I-003/model1/full_train_libero_all/
```

主要产物包括：

- `model1_summary.json`
- `run_report.md`
- `adapter_architecture.md`
- `metrics.csv`
- `training_curves.csv`
- `checkpoint_manifest.csv`
- `trajectory_window_manifest.csv`
- `environment.md`
- `repo_snapshot.md`
- `config_snapshot/`

其中 `model1_summary.json` 是最重要的总览文件，`run_report.md` 适合快速阅读，`adapter_architecture.md` 用来说明模型结构和 VLA-Adapter 继承关系。

## 训练完成后的必要步骤

full train 完成后不能直接声称可真机部署。下一步必须至少完成：

1. full-horizon LIBERO evaluation：检查长时序动作是否还能稳定。
2. closed-loop LIBERO rollout：检查真正闭环控制是否成功。
3. action normalization / control frequency audit：确认动作尺度、控制频率、gripper 逻辑可以迁移。
4. robot-transfer preflight：再进入真机接口适配。
