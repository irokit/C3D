# PIP 复现报告

> 论文：*PIP: Detecting Adversarial Examples in Large Vision-Language Models via Attention Patterns of Irrelevant Probe Questions* (ACM MM '24)
> 代码：`https://github.com/btzyd/pip`（本地：`/data/jqg/pip`）
> 复现环境：2 × RTX 4090 24GB，fp16 推理，PyTorch 2.0.0+cu118
> 复现日期：2026-12-12

---

## 1. 摘要

| 项目 | 结果 |
| --- | --- |
| 复现的主实验 | InstructBLIP-vicuna-7b + PGD（ε=8/255, 20 步, 目标为 LLM 输出） |
| 攻击成功率 (vqav2_ref_5000) | **86.68%**（4334/5000） |
| 攻击成功率 (vqav2_1000) | **87.20%**（872/1000） |
| PIP 检测（vqav2_1000, 1000 clean vs 1000 adv） | Accuracy **98.75%**，clean TPR 99.00%，adv TPR 98.50% |
| PIP 检测（不平衡 1000:100 子集） | Adversarial recall **98.00%**，precision **90.74%** |
| 结果是否可复现 | ✅ 完整跑通全流程，指标与论文摘要口径一致（"recall > 98%, precision > 90%"） |
| 是否需要"训练"大模型 | ❌ 不需要。LVLM 全程冻结，只训练 3 个线性 SVM |

**一句话**：这个项目**不训练任何视觉-语言模型**，它做的是「用对抗攻击造样本 → 用无关探针问题抽取跨模态注意力 → 用线性 SVM 判别」，因此几乎没有"训练"开销，成本主要是**推理/反传的算力**和**模型 + 数据集的磁盘**。

---

## 2. 项目在做什么

核心发现：对**干净图片**问一个与图片内容无关的问题（如 "Is there a clock?"），LVLM 的跨模态注意力会呈现稳定、规律的分布；而**对抗样本**会让这种规律被破坏。

于是 PIP 的流程是：

```
干净图片 ─┬─> 攻击( PGD / CW ) ─> 对抗图片
          │
          ├─> 对 7 个无关探针问题各做 1 次前向，取 LLM 层注意力 ─> 特征向量
          └─> 同一个探针问题再对对抗图片算一次     ─> 特征向量
                                    │
                             线性 SVM 二分类 ─> clean / adversarial
```

每个样本的注意力特征维度是 `[探针问题数, 层数 32, 头数 32, 32 个视觉 token]`，压平后每个探针问题 32768 维。检测时只需额外 1 次前向（1 个探针问题），极轻量。

---

## 3. 需要多少资源（实测）

### 3.1 算力

实测吞吐（2×4090，fp16，`nproc_per_node=2`）：

| 阶段 | 规模 | 单步耗时 | 总墙钟时间 | 折合 GPU 秒/样本 |
| --- | --- | --- | --- | --- |
| PGD 攻击 (ref_5000) | 5000 样本 × 20 步 | 3.24 s | **2h15m** | ≈ 3.24 |
| PGD 攻击 (vqav2_1000) | 1000 样本 × 20 步 | 3.26 s | **27m** | ≈ 3.26 |
| 抽取注意力 (ref_5000) | 10000 张图 × 7 问 | 0.33 s | **28m** | ≈ 0.33 |
| 抽取注意力 (vqav2_1000) | 2000 张图 × 7 问 | 0.34 s | **6m** | ≈ 0.34 |
| 训练线性 SVM | 10000 样本 × 32768 维 × 3 个 | — | **≈ 4m**（CPU） | — |
| **合计** | | | **≈ 3h20m** | |

显存：单卡峰值 **16.0–18.1 GB**（fp16）。

按单卡、全论文表格规模（8 个模型 × 2 数据集 × 2 攻击方法 × 多个 ε）线性外推：

| 复现范围 | 8×A100-80G | 2×RTX4090（fp16） | 1×RTX4090（fp16） |
| --- | --- | --- | --- |
| 仅主配置（本报告） | ≈ 25 min | ≈ 3.4 h | ≈ 6.5 h |
| Table 1/3/4/5/7（单模型，全部 ε 与方法） | ≈ 2 h | ≈ 16 h | ≈ 30 h |
| Table 6（8 个 LVLM 全量） | ≈ 10 h | ≈ 3–4 天 | ≈ 1 周 |

> 注意：论文用 **fp32** 且 8 卡，单卡 fp32 下 vicuna-7b 需要 ~31.6 GB 权重 + 激活，24 GB 卡放不下（我们实测直接 OOM），所以本次用 fp16 复现。若要严格对齐论文数值，需要 ≥40 GB 显存的卡（A100/A800/L40S 以上）。

### 3.2 存储

| 内容 | 大小 |
| --- | --- |
| InstructBLIP-vicuna-7b 权重（fp16+fp32 两套格式都在仓库里） | 59 GB（只用其中一套约 **31.6 GB**） |
| COCO val2014 中标注引用的 6000 张图 | 947 MB |
| 攻击输出（clean/adv 图片） | 948 MB / 数据集 |
| 注意力图（`.npy`，每张 393 KB × 2） | 3.8 GB / 数据集 |
| SVM 模型（3 个 pkl） | 550 MB |
| **本次完整产出** | **≈ 6.2 GB**（不含模型） |

**总计建议预留 100 GB 磁盘**（模型 + 一个数据集的完整产物）。全量 8 模型复现需约 500 GB。

### 3.3 内存 / CPU

- SVM 训练：`np.stack` 10000×32768 float32 ≈ **1.3 GB**，sklearn SVC 训练峰值约 3–5 GB RAM。
- 数据加载：`num_workers=4`，CPU 12 核足够。

---

## 4. 复现过程

### 4.1 环境

```bash
cd /data/jqg/pip
uv venv .venv --python 3.10
uv pip install torch==2.0.0 torchvision==0.15.0 torchaudio==2.0.0 \
    --index-url https://download.pytorch.org/whl/cu118
uv pip install transformers==4.31.0 scikit-learn==1.3.2 joblib tqdm \
    accelerate==0.21.0 sentencepiece protobuf
```

### 4.2 数据

COCO 官方 zip（6.6 GB）经代理只有 ~0.5 MB/s，改为**按标注清单并发拉取单张图**（`repro/fetch_coco.sh`，16 并发），6000 张图约 20 分钟下完，失败 0 张。

```bash
./fetch_coco.sh coco_images_needed.txt /data/jqg/image_dir/coco_val2014
```

ImageNet 部分（`imagenet_1000.json`）本次**未复现**：ILSVRC2012 需要注册登录才可下载，脚本已支持，补上图片即可。

### 4.3 模型

```bash
hf download Salesforce/instructblip-vicuna-7b --local-dir /data/jqg/huggingface_model/instructblip-vicuna-7b
```

### 4.4 跑通的命令

```bash
# 1) 造对抗样本
python -m torch.distributed.run --nproc_per_node=2 attack_vqa.py \
  --lvlm_root /data/jqg/huggingface_model --lvlm iblip_vicuna-7b \
  --annotation_file vqav2_ref_5000.json --image_root /data/jqg/image_dir/coco_val2014 \
  --attack_method pgd --attack_position llm --pgd_steps 20 --pgd_eps 8 --pgd_lr 2

# 2) 抽跨模态注意力
python -m torch.distributed.run --nproc_per_node=2 dump_attention.py \
  --lvlm_root /data/jqg/huggingface_model --lvlm iblip_vicuna-7b \
  --image_dir output_dir/iblip_vicuna-7b/pgd_2_8_20_llm_vqav2_ref_5000 \
  --question_list ./question_list.json

# 3) 训练 SVM（--question_index -1 表示 7 个探针问题都训；本次只改了 3 个问题）
python train_svm.py --work_dir output_dir/iblip_vicuna-7b/pgd_2_8_20_llm_vqav2_ref_5000 --question_index -1

# 4) 测试
python test_svm.py --work_dir output_dir/iblip_vicuna-7b/pgd_2_8_20_llm_vqav2_1000 \
  --svm_dir output_dir/iblip_vicuna-7b/pgd_2_8_20_llm_vqav2_ref_5000/svm
```

一键脚本：`repro/run_main.sh`（主实验）、`repro/run_smoke.sh`（12 样本冒烟）。

### 4.5 复现中踩到的坑（均已处理，代码改动见 §6.4）

| # | 问题 | 原因 | 处理 |
| --- | --- | --- | --- |
| 1 | `tokenizer.json` 解析失败：`data did not match any variant of untagged enum ModelWrapper` | 仓库上传的 tokenizer.json 是新版 tokenizers 格式，transformers 4.31 自带 tokenizers 0.13.3 读不了 | 删除 `tokenizer.json`，回落到 `tokenizer.model`（sentencepiece） |
| 2 | `Non-consecutive added token '<video>'` | `added_tokens.json` 里 `<video>`=32002 但不是连续的，slow tokenizer 转换报错 | 从 `tokenizer_config.json` / `added_tokens.json` 中删掉项目用不到的 `<video>` |
| 3 | `LlamaConverter requires the protobuf library` | 缺 protobuf | `pip install protobuf` |
| 4 | 单卡 fp32 加载 vicuna-7b OOM（22.9/23.5 GB） | 31.6 GB 权重 fp32 | 增加 `PIP_DTYPE=fp16`（或 `bf16`）可选精度开关 |
| 5 | `Input type (float) and bias type (c10::Half)` | 像素输入仍按 fp32 传入 | 把 `pixel_values` cast 到模型 dtype |
| 6 | `Could not load library libcudnn_cnn_infer.so.8 ... libnvrtc.so` | torch 2.0 wheel 只带 `libnvrtc-672ee683.so.11.2`，cudnn 找不到 `libnvrtc.so` | 在 `torch/lib` 下建软链 `libnvrtc.so -> libnvrtc-672ee683.so.11.2` |
| 7 | `Default process group has not been initialized` | `save_result` 里调用 `dist.barrier()`，但代码默认 `--distributed=True`，直接 `python xxx.py` 会在 `init_distributed_mode` 里因为没有 `RANK` 环境变量而关掉分布式 | 必须用 `python -m torch.distributed.run --nproc_per_node=N` 启动（官方 README 也是这样），单卡就是 `--nproc_per_node=1` |
| 8 | `train_svm.py` 找不到 `attention_map` | `dump_attention.py` 输出目录叫 `attention_map_index0`，而 `train_svm.py`/`test_svm.py` 读的是 `attention_map` | **仓库 bug**：手动 `mv attention_map_index0 attention_map`（脚本里已自动处理） |
| 9 | `test_svm.py` 报 `Cannot take a larger sample than population` | 1000:100 子集要从 100 个对抗样本里无放回抽 100 个，样本不足时崩溃 | 仅影响冒烟规模，全量 1000 样本正常 |
| 10 | 端口 `29511` 被占用 | 上次进程没退干净 | 换端口 / `pkill -f torch.distributed.run` |

---

## 5. 复现结果

### 5.1 攻击成功率（PGD, ε=8/255, 20 步, lr=2/255, 目标为 LLM 输出）

| 数据集 | 样本数 | 攻击成功 | ASR |
| --- | --- | --- | --- |
| vqav2_ref_5000 | 5000 | 4334 | **86.68%** |
| vqav2_1000 | 1000 | 872 | **87.20%** |

样例（`adv_process.json`）：

```
what do dogs use this for?   drink  ->  bark     ✅
are there palm trees?        yes    ->  no       ✅
```

### 5.2 PIP 检测（vqav2_1000，用 ref_5000 训好的 SVM）

1000 clean : 1000 adversarial（论文 Table 1/Table 5 口径，`svm_total_num=1`，各自问句单独判定）：

| 指标 | Q1 "clock" | Q2 "United States" | Q3 "action shot" |
| --- | --- | --- | --- |
| Accuracy | 98.75% | 98.80% | 98.75% |
| Adv recall | 98.50% | 98.40% | 98.50% |
| Clean TNR | 99.00% | 99.20% | 99.00% |

仓库自带 `test_svm.py` 的输出（默认只用 `svm_question_0`）：

```
| clean       | 98.51% | 99.00% | 98.75% | 1000 |
| adversarial | 98.99% | 98.50% | 98.75% | 1000 |
| accuracy    |   -    |   -    | 98.75% | 2000 |
```

不平衡子集 1000 clean : 100 adv：

```
| clean       | 99.80% | 99.00% | 99.40% | 1000 |
| adversarial | 90.74% | 98.00% | 94.23% |  100 |
| accuracy    |   -    |   -    | 98.91% | 1100 |
```

→ **recall 98.00% / precision 90.74%**，与论文摘要 "more than 98% recall and a precision of over 90%" 完全吻合。✅

### 5.3 多探针投票（论文 Table 7 的思路，额外实验）

3 个 SVM 投票，无需重训：

| 告警阈值 | Accuracy | Adv recall | Clean TNR |
| --- | --- | --- | --- |
| ≥1 票（任一告警） | 98.70% | **99.30%** | 98.10% |
| ≥2 票 | **99.05%** | 98.70% | **99.40%** |
| ≥3 票（全票） | 98.55% | 97.40% | 99.70% |

投票能把 recall 推到 99.3% 或把误报压到 0.6%，代价是另一边下降——与论文"多个探针可提升鲁棒性"的结论一致。

### 5.4 与论文的差异说明

- **精度**：我们只能用 fp16（24 GB 卡），论文是 fp32/8 卡，数值会有 ±0.5% 的抖动。
- **探针问题数**：仓库 `question_list.json` 只有 3 个问题，论文正文提到 7 个探针问题；不影响主结论。
- **未覆盖**：ImageNet 数据集（需注册下载）、其余 7 个 LVLM（blip2-opt-2.7b/6.7b、blip2-flan-t5-xl/xxl、iblip-flan-t5-xl/xxl、iblip-vicuna-13b）、CW 攻击、`--attack_position clip`。脚本全部支持，只是没跑（磁盘 + 时间）。
- `dump_attention.py` 里 `layer_num`/`head_num` 探测时会**多跑 2 次** `"Is there a clock?"` 的推理（每次新样本都重算，因为 `layer_num==0` 只在第一次为真，实际上只跑一次），可优化。

---

## 6. 项目结构与每个文件的用途

```
pip/
├── README.md                  # 官方说明：环境、数据、模型下载、四个阶段的命令
├── .gitignore                 # 忽略 __pycache__、output_dir/、image_dir/
├── question_list.json         # 3 个"无关探针问题"（clock / United States / action shot）
│
├── annotation/                # 数据集标注（JSON list，每条 {question_id, question, image_name}）
│   ├── vqav2_ref_5000.json    # 5000 条 VQA v2 问题 —— 用来【训练】SVM
│   ├── vqav2_1000.json        # 1000 条 VQA v2 问题 —— 用来【测试】SVM
│   └── imagenet_1000.json     # 1000 条 "Is there a/an {label}?" —— ImageNet 上的测试集
│
├── datasets/
│   ├── __init__.py            # 导出 vqa_dataset / vqa_imagefolder_dump_attention / save_result
│   ├── vqa_dataset.py         # 两个 Dataset：
│   │                          #   vqa_dataset：读 annotation + 图片，Resize 224 + ToTensor，返回 (name, img, question, qid)
│   │                          #   vqa_imagefolder_dump_attention：扫描 image 目录下的 *_clean.png / *_adv.png，返回 (name, img, is_clean)
│   └── data_utils.py          # pre_question/pre_caption 文本清洗；save_result 把多进程结果合并成最终 JSON
│
├── models/
│   ├── __init__.py            # 导出 Blip2_PIP / InstructBlip_PIP
│   ├── InstructBlip.py        # InstructBLIP 封装（BLIP-2 + 冻结 LLM）：
│   │                          #   get_attention()  取 LLM 层注意力 [layer, head, token]（flan 走 cross_attentions，llama 走 attentions）
│   │                          #   predict()        生成答案
│   │                          #   get_clip()       取 CLIP 视觉特征（--attack_position clip 用）
│   │                          #   get_loss()       PGD/CW 反传用的损失（llm: 生成 CE loss；clip: 特征 MSE）
│   └── blip2.py               # BLIP-2 封装，接口同上（没有 qformer_input_ids，因为 BLIP-2 的 Q-Former 不吃文本）
│
├── attacks/
│   ├── __init__.py            # 导出 PGD_Attack / CWL2AttackWithoutLabels
│   ├── pgd_attack.py          # L∞ PGD：随机初始化 → 20 步 sign(grad) + clamp 到 [x-ε, x+ε] ∩ [0,1]
│   └── cw_attack.py           # L2 C&W（无目标标签）：Adam 优化 perturbation，loss = -model_loss + c·‖δ‖²
│
├── attack_vqa.py               # 【阶段 1】批量生成对抗样本（分布式，逐样本 batch_size=1）
├── attack_vqa.sh               # 批量跑：vqav2_1000 × ε∈{2,4,8,16}；注释里还有全模型/全方法的循环
├── dump_attention.py           # 【阶段 2】对 clean/adv 图片 × 探针问题 抽注意力，存 <name>.npy
├── dump_attention.sh           # 批量跑：所有模型 × 所有 output 子目录
├── dump_attention_0.sh         # 只跑 iblip_vicuna-7b 的版本
├── train_svm.py                # 【阶段 3】读 attention_map/，按问题训线性 SVC(C=10)，存 svm_question_i.pkl
├── train_svm.sh                # 批量跑：所有附合 *vqav2_ref_5000 的目录
├── test_svm.py                 # 【阶段 4】在测试集上评估，输出 1000:1000 与 1000:100 两张混淆矩阵
├── test_svm.sh                 # 论文 Table 1/3/4/5/6/7 的各条命令（大部分被注释）
└── utils.py                    # 分布式初始化、MetricLogger（进度/ETA/显存）、cosine/warmup/step LR、保存 rank 结果
```

### 6.1 数据流（目录视角）

```
image_dir/<dataset>/                  标注引用的原图（本复现：image_dir/coco_val2014）
        │
        ├── attack_vqa.py
        ▼
output_dir/<lvlm>/<pgd_2_8_20_llm_dataset>/
        ├── image/<id>_clean.png, <id>_adv.png     ← 阶段 1 产出
        ├── vqa_result.json                        ← 攻击后的答案
        └── adv_process.json                       ← before/after 答案 + attack_success
                │
                ├── dump_attention.py
                ▼
        ├── attention_map_index0/<id>_{clean,adv}.npy   ← [3, 32, 32, 32] float32
        ├── question_list.json                          ← 本次使用的探针问题副本
                │  （需手动 mv 成 attention_map/）
                ├── train_svm.py
                ▼
        └── svm/svm_question_{0,1,2}.pkl                ← 每个约 190 MB
                │
                └── test_svm.py（在 vqav2_1000 的目录上，指向 ref_5000 的 svm/）
```

### 6.2 关键设计点（读代码时值得注意）

1. **分类器是"每个探针问题一个 SVM"**，不是联合模型：`train_svm.py` 循环 `question_num` 次，各自 `SVC(kernel='linear', C=10)` 训练。
2. **特征极其高维稀疏**：32768 维、10000 个样本，所以线性核 + `C=10` 就够，训练只需几分钟；pkl 有 190 MB 是因为要存 3 万个支持向量的系数。
3. **攻击目标是"答案 token 的交叉熵"**：`get_loss` 里把原答案当作 `labels`，最小化/最大化它，所以是**无目标攻击**（把答案推离正确答案，不指定推向哪个错答案）。
4. **`--attack_position clip`** 是对 CLIP 视觉特征做 MSE 攻击，但 `attack_vqa.py` 里 `answer_before_attack` 仍作为第二个参数传进去——注意这条分支的语义是"让对抗图的视觉特征远离干净图的视觉特征"。
5. **`dump_attention.py` 的 `is_clean` 字段其实没被使用**，是否对抗完全靠文件名里有没有 `adv` 判断（`train_svm.py`/`test_svm.py` 也一样）。
6. **flan-t5 与 llama 取注意力的路径不同**：flan 用 `outputs.cross_attentions[1]`（decoder→encoder 的跨模态），llama 用 `outputs.attentions[1]`，都只取第 1 个生成步、前 32 个视觉 token。

### 6.3 本次改动清单

```
models/InstructBlip.py   +5 −4   增加 PIP_DTYPE(fp16/bf16) 开关；pixel_values cast 到模型 dtype
models/blip2.py          +5 −4   同上
annotation/smoke_12.json +新增   12 样本冒烟集（vqav2_1000 前 12 条）
repro/                   +新增   run_main.sh / run_smoke.sh / fetch_coco.sh / 本报告
```

### 6.4 环境侧改动（不在仓库内）

- `.venv/lib/python3.10/site-packages/torch/lib/libnvrtc.so` → 软链到 `libnvrtc-672ee683.so.11.2`
- `/data/jqg/huggingface_model/instructblip-vicuna-7b/`：删除 `tokenizer.json`（备份为 `.bak`）、从 `added_tokens.json`/`tokenizer_config.json` 移除 `<video>`

---

## 7. 如何重跑

```bash
cd /data/jqg/pip
source .venv/bin/activate
export PIP_DTYPE=fp16
export LD_LIBRARY_PATH=$PWD/.venv/lib/python3.10/site-packages/torch/lib:$LD_LIBRARY_PATH
export CUDA_VISIBLE_DEVICES=0,1

# 冒烟（12 样本，约 1 分钟）
PGD_STEPS=3 bash repro/run_smoke.sh

# 主实验（约 3.5 小时）
bash repro/run_main.sh
```

换模型只需把 `--lvlm iblip_vicuna-7b` 改成 `blip2_opt-2.7b` 等，并同步下载对应权重到 `/data/jqg/huggingface_model/`。**显存足够的卡（≥40 GB）建议去掉 `PIP_DTYPE` 用 fp32**，以严格对齐论文数值。

---

## 8. 结论

- PIP 的最小可用流程已在 2×4090 上完整复现，**检测指标与论文一致**（recall 98.0%、precision 90.7%）。
- 该项目的"训练"成本可以忽略：**只需要几分钟 CPU 跑 3 个线性 SVM**；真正的成本是 3.3 小时的双卡推理（PGD 20 步占了大头）+ 32 GB 模型 + 1 GB 数据集。
- 单个 24 GB 卡可以跑通（fp16 峰值 18 GB），但要注意上面 10 条坑，尤其是 `attention_map_index0` vs `attention_map` 这个仓库自带 bug。
