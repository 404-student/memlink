# MemLinkBench

当前代码用于准备 MemInStream 的 **State Tracking & Updating** 和 **Multi-Evidence Integration** 子集，并运行 Qwen-VL 的直接视频问答、分段记忆、关联更新和连续记忆方法。[MemInStream 论文](https://arxiv.org/abs/2611.15640)

## 环境

使用 Python 3.10 或以上版本。在仓库根目录执行以下命令。实际运行 Qwen 时建议使用 CUDA，并安装相互匹配的 PyTorch 和 TorchVision。

```bash
python -m pip install -r requirements.txt
```

## 1. 准备 MemInStream 子集

```bash
python -m scripts.prepare_meminstream
```

脚本先读官方 `annotations.json`，按类别和题量筛选 QA，再按视频路径去重。默认通过 HTTP Range 读取 Hugging Face ZIP 中需要的视频。结果写到 `data/MemInStream/annotations.json` 和 `data/MemInStream/videos/`。同一视频被多道保留题引用时只写一份。重跑可复用已经提取的视频，QA 文件在所有目标视频齐全后发布。[官方标注和数据格式](https://github.com/HKUST-LongGroup/MemInStream#prepare-the-annotations)

当前官方标注中的两类合计 **1,892 题、1,817 个不同的视频路径**。其中状态跟踪与更新 641 题，多证据整合 1,251 题。

用 `--category state-tracking` 选状态跟踪与更新，用 `--category multi-evidence` 选多证据整合。省略 `--category` 时选两类。`--limit N` 在类别筛选后按标注顺序最多取 N 题。为每个子集指定单独的输出目录。

```bash
python -m scripts.prepare_meminstream --limit 10 --output-dir data/MemInStream-smoke
python -m scripts.prepare_meminstream --category state-tracking --limit 50 --output-dir data/MemInStream-state-50 --annotations meminstream-annotations.json
python -m scripts.prepare_meminstream --category multi-evidence --limit 50 --output-dir data/MemInStream-evidence-50 --annotations meminstream-annotations.json
```

如果还要控制样本的视频体积，可以加 `--max-video-mib 32`。脚本先读 ZIP 索引，再按解压后的单个视频文件大小筛选，最后按标注顺序取前 `--limit` 题。这个参数使用默认的 HTTP Range 模式或本地 `--archives-dir`。下载时会显示 ZIP 中命中的视频数、压缩体积和单个视频的传输进度。

```bash
python -m scripts.prepare_meminstream --annotations meminstream-annotations.json --category state-tracking --limit 50 --max-video-mib 32 --output-dir data/MemInStream-state-50-max32
python -m scripts.prepare_meminstream --annotations meminstream-annotations.json --category multi-evidence --limit 50 --max-video-mib 32 --output-dir data/MemInStream-evidence-50-max32
```

如果获取 ZIP 元数据的 HEAD 请求连接超时，可用服务器可达的 HTTP 代理，或用 `HF_ENDPOINT` 指定可达的 Hugging Face 镜像。ZIP 的存储地址也需要可达并支持 HTTP Range。通过第三方镜像下载此公开数据时，可设 `HF_HUB_DISABLE_IMPLICIT_TOKEN=1` 以匿名访问。`HF_HUB_ETAG_TIMEOUT` 控制读取 ZIP 元数据的超时秒数。[Hugging Face 下载环境变量](https://huggingface.co/docs/huggingface_hub/package_reference/environment_variables)

若网络环境限制 ZIP 范围读，`--download-archives` 会逐包下载、提取并清理临时 ZIP。官方单个包约 29–41 GB。已有本地副本时，可以通过 `--annotations` 和 `--archives-dir` 直接读取。[官方视频文件](https://huggingface.co/datasets/zizi32/MemInStream/tree/main)

```bash
python -m scripts.prepare_meminstream --download-archives
python -m scripts.prepare_meminstream --annotations path/to/annotations.json --archives-dir path/to/zips
```

## 2. 运行基础模型评测

```bash
python -m scripts.evaluate_meminstream --model qwen2.5-vl-7b
python -m scripts.evaluate_meminstream --model qwen3-vl-8b
```

模型分别对应 `Qwen/Qwen2.5-VL-7B-Instruct` 和 `Qwen/Qwen3-VL-8B-Instruct`。推理使用原始检查点和贪心解码。每题将采样的视频帧、视频时间范围、问题和选项（如有）直接送入模型。[官方 Qwen 评测实现](https://github.com/HKUST-LongGroup/MemInStream/blob/main/qwen-eval/README.md)

默认 `--sampling recent --num-frames 30` 对应论文 §5.2 的近期 30 帧设定，从提问前 30 秒每秒最多采一帧。`--num-frames 4` 切换到论文的 4 帧设定，`--sampling prefix` 则在整个已观察前缀均匀抽取最多指定帧数。计分比较预测和标准答案。证据区间与任务标签保留在标注里，用于分析和分组。[论文基线设定](https://arxiv.org/html/2611.15640v1#S5.SS2)

`--model-path` 指定本地检查点。可用 `--limit` 做小样本推理，并通过 `--output-dir` 指定新的结果目录。

```bash
python -m scripts.evaluate_meminstream --model qwen3-vl-8b --model-path path/to/Qwen3-VL-8B-Instruct --dataset-dir data/MemInStream-smoke --limit 5 --output-dir results/qwen3-smoke
```

每次运行写入 `predictions.jsonl` 和 `metrics.json`，报告总体、两大类和各子任务的准确率及计分题数。选择题按答案集合完全匹配计分，判断和整数计数题按标准答案计分。开放题保留在子集中，并在结果中标为排除。无法解析的模型答案和无效的客观题参考答案计错并单独计数。完整运行结束后才发布准确率。[官方评分规则](https://github.com/HKUST-LongGroup/MemInStream/blob/main/qwen-eval/score_predictions.py)

## 3. 运行显式记忆基线

```bash
python -m scripts.evaluate_meminstream --model qwen2.5-vl-7b --baseline segment-memory
python -m scripts.evaluate_meminstream --model qwen2.5-vl-7b --baseline linked-memory
```

两种基线都从视频开头按 1 FPS 读取，每段 63 秒，相邻两段重合 3 秒。最后一段在提问时刻截断。例如在第 130 秒提问时，模型依次处理 `[0, 63)`、`[60, 123)`、`[120, 130)`。每题重新构建记忆。模型读每段时为它独立生成文本记忆，保存起止秒数和内容。提问时只把按时间排列的全部当前记忆和题目交给模型作答。

- `segment-memory` 使用各段独立生成的记忆。
- `linked-memory` 在生成新记忆后，用 TF-IDF 余弦相似度从全部历史记忆中选出最相关的一条。分数并列时选最近一条。把选中的历史记忆、新记忆及各自对应的原视频片段一起交给模型，更新两段记忆的文本，保留原时间范围。后续匹配和最终作答都使用更新后的记忆。

`--memory-max-new-tokens` 默认是 256，控制单段记忆的生成预算。`--max-new-tokens` 仍控制最终答案。两种基线复用相同的评分流程。`predictions.jsonl` 中的 `memories` 保存答题时实际用到的记忆，`links` 保存关联更新所选的两条记忆的索引和相似度，索引从 0 开始。

## 4. 运行连续记忆方法

```bash
python -m scripts.evaluate_meminstream --model qwen2.5-vl-7b --baseline continuous-memory
python -m scripts.evaluate_meminstream --model qwen3-vl-8b --baseline continuous-memory
```

每题从空记忆开始，沿用 1 FPS、63 秒分段和 3 秒重叠，末段截断到提问时刻。

1. **抽取线索。** 模型读取当前片段和原视频时间戳，返回人物、物体、动作和文字的结构化观察。程序把证据帧号转换成原视频时间。
2. **取回前情。** 程序带入未完成任务和重叠区日志，按可见名称或编号精确匹配、TF-IDF 余弦相似度的顺序检索历史，并补充相关的待确认记录。
3. **提出更新。** 模型读取当前片段、观察和取回的记忆，给出实体对齐、事件解释、状态更新及对旧歧义的修订。
4. **写回和作答。** 程序校验引用，分配稳定 ID，复用重叠区旧日志，并追加新证据、状态变化和修订。到提问时，模型只用状态表、事件日志和题目作答。

`--history-top-k` 默认取 6 条历史匹配，未完成任务、重叠区、相关待确认项和引用的证据另行补充。`--memory-max-new-tokens` 在此模式下默认是 1024，分别用于抽取和对齐调用。结构化输出校验失败时重试一次。再次失败时，保留已有记忆和已校验的本段观察，并将未对齐的实体登记为待确认。

`predictions.jsonl` 中的 `state_table` 保存最新状态和证据引用，`event_log` 保存观察、事件、更新和修订。`segments` 记录每段检索到的日志 ID、复用的观察，以及重试后仍未通过校验的阶段。`observed_at` 是原始观察时间范围，`written_at` 是写入记忆时已处理到的时间。准确率仍写入 `metrics.json`。
