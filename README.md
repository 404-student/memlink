# MemLinkBench

当前代码用于准备 MemInStream 的 **State Tracking & Updating** 和 **Multi-Evidence Integration** 子集，并运行 Qwen-VL 的直接视频问答、分段记忆、关联更新和连续记忆方法。[MemInStream 论文](https://arxiv.org/abs/2611.15640)

## 环境

使用 Python 3.10 或以上版本。在仓库根目录执行以下命令。实际运行 Qwen 时建议使用 CUDA，并安装相互匹配的 PyTorch 和 TorchVision。

```bash
python -m pip install -r requirements.txt
```

## 1. 准备 MemInStream 子集

复现固定的 [630 题子集](data_prepare/meminstream/README.md) 时，按链接中的步骤下载并校验 623 个视频，评测时指定 `--dataset-dir data/MemInStream-630`。下方命令默认准备两个类别的全部题目。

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

## 4. 连续记忆里程碑版本（timed-events-v1）

使用与其他基线相同的评测环境，仅加载一个 Qwen-VL 检查点。已取消独立的 Observation Parser。以下命令在仓库根目录运行，使用已准备好的 MemInStream-630 数据，不加 `--limit` 即评测全部入选题目。

```bash
python -u -m scripts.evaluate_meminstream \
  --model qwen3-vl-8b --baseline continuous-memory \
  --dataset-dir data/MemInStream-630 --device cuda:0 \
  --window-cache-dir cache/qwen3-timed-events-v1 \
  --output-dir results/qwen3-timed-events-630
```

服务器使用本地权重时可加 `--model-path /path/to/Qwen3-VL-8B-Instruct`。评测前可以用 `--limit 3 --save-debug` 和**另一个输出目录**试跑，正式运行可复用同一缓存。所有基线通过同一个 `make_prompt()` 构造题目和选项，允许回答多个字母，并按答案集合完全匹配评分。

### 事件提取与关联

1. **时间窗口。** 每题从空记忆开始，按 1 FPS 读取互不重叠的 30 秒窗口，末窗截到提问时刻。例如第 62.25 秒提问时，窗口为 `[0,30)`、`[30,60)`、`[60,62.25)`。每个未缓存窗口只调用一次视觉模型。程序把可用的局部采样秒数按 5 秒分组提供，不重复读取视频。
2. **细节。** 模型按时间写短句，把动作、物体、去向、品牌和可见文字放在一起。屏幕操作保留数值、公式、选项和修订前后的差异。时间由模型估计，程序检查采样范围、顺序和窗口上界。无效时间降级为窗口级证据，描述仍保留。没有标出实体的句子仍参与问答。
3. **防循环。** 持续状态只描述一次，重复动作优先给出有证据支持的次数和时间。仅在视觉提取时周期性检查已生成的完整行。1–4 行的模式连续出现至少三轮、覆盖至少六行时，可提前停止生成。写入前再次检查，保留一轮和其他独立信息，标明次数不确定。不同时间的相同动作不会因文字相同被合并。此规则可能压缩没有独立时间证据的真实重复，也无法检测所有改写式循环。
4. **跨窗关联。** 每条自然语言观察分配独立的 `V` 编号。对模型用花括号标出的主要对象，程序按类别、颜色、可见编号和描述检索历史轨迹。每窗至多一次纯文本调用，批量判断是否同一对象。前窗末 5 秒和当前窗首 5 秒的观察才允许标记为同一事件的延续。相同物体上的不同动作仍是独立记录。关联结果不能覆盖原始描述。
5. **答题。** 提问时才加入题目和选项。模型读取按时间排列的全部事件。举例来说，下面的 V2 为 V1 补充标签信息，V3 是同一物体上的新动作。

```text
[0-30s]
V1 ~28s: Lifts a white box from the shelf.
[30-60s]
V2 ~31s (continues V1): Turns the white box to reveal the Oral-B label.
V3 ~43s (same item as V1): Returns the white box to the shelf.
```

`--memory-max-new-tokens` 控制每窗视觉输出上限，默认 224。`--history-top-k` 控制每项的历史候选数，默认 6，支持 1–26。`--max-new-tokens` 仍单独控制最终答案。运行版本、模型和预算写入 `metrics.json`。

### 缓存与中断恢复

`--window-cache-dir` 可选，缓存独立视觉窗口的原始文本、局部采样时间及循环停止标记，不缓存视频、题目、标准答案或跨窗判断。缓存键包含模型、检查点路径或名称、提取版本与提示、视频路径、大小、修改时间、窗口起止和输出预算。若原路径下的权重被替换，请换缓存目录。

若运行中断，保持相同缓存目录，换一个新的 `--output-dir` 再运行。已缓存窗口会跳过视频采样和视觉推理，关联、问答和评分会重新执行。旧输出目录不被覆盖。比较速度时请使用空缓存，或同时报告命中数。

### 评测文件与指标

- `predictions.jsonl` 保存题目信息、答案、评分和每题的 `memory_stats`。
- `memories.jsonl` 保存实际送入最终问答的记忆文本，按 `index` 关联。未调用模型的题目没有记忆记录。
- `metrics.json` 在完整运行后发布。除准确率外，`memory.totals` 和 `memory.mean_per_question` 按实际生成记忆的题目汇总。先检查 `loop_window_rate`（疑似循环窗占比）、`token_limit_rate`（达到视觉输出上限的窗口占比）、`timed_event_rate`（有效时间覆盖率）和 `marked_event_rate`（带主要对象标记的事件比例）。
- `--save-debug` 额外写入 `debug.jsonl`，包含各窗原始视觉回复、命中情况、循环诊断、匹配候选和模型选择。

| 每题统计 | 含义 |
|---|---|
| `visual_calls`、`cache_hits`、`match_calls` | 实际视觉调用、窗口缓存命中、纯文本关联调用，不含最终作答 |
| `sample_seconds`、`visual_seconds`、`link_seconds` | 采样、视觉生成、检索与关联耗时 |
| `memory_seconds`、`bytes` | 记忆总耗时（含首次加载与缓存读写，不含最终问答）和实际记忆文本的 UTF-8 字节数 |
| `loop_windows`、`early_stops`、`loop_lines_removed` | 疑似循环窗口数、触发提前停止的窗口数、压缩的行数，包含缓存来源的诊断 |
| `token_limit_windows` | 视觉回复长度达到 token 预算的窗口数，用于排查可能的截断，并不保证每个窗口都丢失了内容 |
| `events`、`timed_events`、`invalid_times`、`empty_windows` | 保留记录数、有有效局部时间的记录数、时间无效数、空窗数 |
| `linked_events`、`continuations` | 关联到更早观察的事件数，其中标记为同一事件延续的数量 |
| `new_tracks`、`auto_links`、`model_links`、`uncertain`、`invalid_choices` | 新建、程序关联、模型关联、未确认和无效选择次数。关联数量不能替代语义正确性评估 |
