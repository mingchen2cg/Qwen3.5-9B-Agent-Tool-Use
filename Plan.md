# Qwen3.5-9B Agent 能力增强微调项目计划

版本：v3  
目标硬件：1 张 A100 80GB  
主模型：`Qwen/Qwen3.5-9B`  
训练方式：LoRA SFT  
项目定位：可写进简历的 agentic tool-use 微调、数据工程、自动评测项目

## 1. 项目目标

本项目不是单纯“跑一次 LoRA 微调”，而是构建一个完整的 agent 能力增强训练与评测系统。

核心目标：

- 整合多个公开 tool-use / function-calling / agent trajectory 数据集
- 统一成 OpenAI-style tool-calling message 格式
- 自建 15k 条可验证 synthetic tool trajectories
- 使用 `Qwen/Qwen3.5-9B` 在单张 A100 80GB 上做 LoRA 微调
- 使用 W&B 记录训练曲线和实验对比
- 构建自动评测 harness
- 做数据来源、LoRA rank、context length、synthetic 数据等消融实验
- 做一个可运行的 demo agent loop

希望提升的能力：

- 是否需要调用工具
- 工具选择是否正确
- 参数 JSON 是否合法
- 参数值是否正确
- 多轮 observation 后是否能继续行动
- 工具失败后是否能恢复
- 不该调用工具时是否能保持普通回答
- final answer 是否基于 observation，而不是幻觉

## 2. 模型和硬件选择

### 2.1 主模型

第一阶段使用：

```text
Qwen/Qwen3.5-9B
```

原因：

- 9B 参数量适合单张 A100 80GB 快速迭代
- LoRA 训练显存压力小，可以把精力放在数据、评测和实验设计上
- 相比直接上 27B / 35B，更容易完整交付项目
- 作为简历项目，完整闭环比单纯更大模型更有说服力

### 2.2 训练设置建议

```yaml
precision: bf16
method: lora
seq_len: 8192
lora_rank: 32
lora_alpha: 64
lora_dropout: 0.05
gradient_checkpointing: true
flash_attention: true
```

如果第一版训练非常顺利，可以再做：

- `seq_len=4096` vs `8192`
- `LoRA rank=16` vs `32`
- `Qwen3.6-27B` 小规模对比实验

## 3. 数据集总体方案

目标总量：

```text
100k samples
```

推荐数据配比：

| 数据源 | 数量 | 主要作用 |
|---|---:|---|
| `Salesforce/xlam-function-calling-60k` | 35k | 单轮 function calling，训练工具选择和参数 JSON |
| `Agent-Ark/Toucan-1.5M` | 20k | 大规模多轮、多工具、MCP-style agent 轨迹 |
| `lambda/hermes-agent-reasoning-traces` 或 `sroecker/hermes-agent-traces-chatml` | 10k | 真实工具执行、terminal/browser/file/coding/multi-tool 轨迹 |
| `Team-ACE/ToolACE` | 10k | 泛化 tool-use / function-calling 数据 |
| `Salesforce/APIGen-MT-5k` | 5k | 高质量多轮 policy agent 样本 |
| 自建 synthetic tool trajectories | 15k | 可控、可验证、可自动评测，是项目亮点 |
| no-tool / negative samples | 5k | 降低模型过度调用工具的问题 |

总计：

```text
35k + 20k + 10k + 10k + 5k + 15k + 5k = 100k
```

## 4. 数据集如何获取

大部分公开数据集都可以从 Hugging Face 获取，但访问方式不同。

### 4.0 数据集真实性核查清单

新增任何数据集前，必须先核查：

- HF repo 是否真实存在
- 是否公开可访问，或者是否需要登录 / 接受条件
- license 是否能用于本项目
- split / subset 是否存在
- 样本量是否足够
- 字段结构是否适合转换成统一 tool-calling 格式

截至 2026-05-19，本计划采用的数据集核查结果如下：

| 数据集 | HF 是否存在 | 访问状态 | License | 样本 / split 信息 | 本项目用途 |
|---|---|---|---|---|---|
| `Salesforce/xlam-function-calling-60k` | 已核查存在 | terms-gated：公开页面可见，但文件需要登录 HF 并接受条件后访问；当前页面未显示需要人工审核 | `cc-by-4.0` | 约 60k，字段包含 `query`、`tools`、`answers` | 单轮 function calling 主力数据 |
| `Agent-Ark/Toucan-1.5M` | 已核查存在 | 公开可访问，数据较大，建议 streaming | `apache-2.0` | 多个 subset：`Kimi-K2`、`OSS`、`Qwen3`、`SFT`，总量约 1.5M+ | 多轮、多工具、MCP-style agent 轨迹 |
| `lambda/hermes-agent-reasoning-traces` | 已核查存在 | 公开可访问 | `apache-2.0` | 两个 subset：`glm-5.1` 约 7.06k，`kimi` 约 7.65k | 原始 Hermes agent reasoning/tool traces |
| `sroecker/hermes-agent-traces-chatml` | 已核查存在 | 公开可访问 | `apache-2.0` | default split 约 18.5k，字段为 ChatML-style `messages` | Hermes traces 的低清洗成本版本 |
| `Team-ACE/ToolACE` | 已核查存在 | 公开可访问 | `apache-2.0` | default train 约 11.3k，字段包含 `system`、`conversations` | 泛化 tool-use / function-calling 数据 |
| `Salesforce/APIGen-MT-5k` | 已核查存在 | 公开页面可见，建议登录并确认使用条件 | `cc-by-nc-4.0` | dataset train 约 5k，字段包含 `conversations`、`tools`、`system` | 高质量多轮 policy agent 样本 |
| `HuggingFaceH4/ultrachat_200k` | 已核查存在 | 公开可访问 | `mit` | `train_sft` 约 208k，`test_sft` 约 23.1k | 抽取普通 no-tool / negative 样本 |
| `HuggingFaceTB/smoltalk` | 已核查存在 | 公开可访问 | `apache-2.0` | 多个 subset，例如 `smol-rewrite`、`smol-summarize`、`smol-magpie-ultra`、`openhermes-100k` | 补充 no-tool / rewrite / summarize 样本 |

明确不采用：

| 名称 | 状态 | 原因 |
|---|---|---|
| `Jcuhfehl/OpenHermes-ChatML` | 未核查到公开可访问 HF 数据集 | 不写入项目依赖，不作为计划数据源 |

### 4.0.1 新增数据集核查流程

每次想加入一个新数据集时，先执行以下检查，再更新计划：

```python
from datasets import get_dataset_config_names, get_dataset_split_names, load_dataset

dataset_name = "ORG/DATASET"

configs = get_dataset_config_names(dataset_name)
print("configs:", configs)

for config in configs[:5]:
    try:
        splits = get_dataset_split_names(dataset_name, config)
        print(config, splits)
    except Exception as exc:
        print(config, exc)
```

如果只有默认 config，可以检查：

```python
from datasets import load_dataset

ds = load_dataset("ORG/DATASET", split="train", streaming=True)
first = next(iter(ds))
print(first.keys())
print(first)
```

核查通过后，在 `reports/dataset_sources.md` 记录：

```text
dataset_name:
  hf_url:
  verified_date:
  access_status:
  license:
  configs:
  splits:
  sample_count:
  key_fields:
  planned_usage:
  known_risks:
```

原则：

```text
没有核查到公开 HF repo 的数据集，不进入 Plan.md。
license 不清楚的数据集，可以作为候选，但不能进入第一版训练数据。
```

### 4.1 环境准备

建议新建环境后安装：

```bash
pip install -U datasets huggingface_hub hf_transfer pyarrow pandas tqdm
```

登录 Hugging Face：

```bash
huggingface-cli login
```

大文件下载可以开启：

```bash
export HF_HUB_ENABLE_HF_TRANSFER=1
```

推荐在项目里写一个统一下载脚本：

```text
scripts/download_datasets.py
```

脚本职责：

- 下载或 streaming 读取 HF 数据
- 保存原始样本到 `data/raw/`
- 记录每个数据集的版本、license、样本数、字段结构
- 不在下载阶段做复杂清洗

推荐输出：

```text
data/raw/
  xlam/
  toucan/
  hermes/
  toolace/
  apigen_mt/
  negative/
reports/
  dataset_sources.md
```

### 4.2 xLAM Function Calling

数据集：

```text
Salesforce/xlam-function-calling-60k
```

用途：

- 作为单轮 function calling 主力数据
- 重点训练 tool selection 和 argument generation

注意：

- HF 页面显示该数据集公开可访问，但文件内容需要登录并接受使用条件后访问
- 这更像 terms-gated / click-through access，不是当前页面显示的人工审核式 gated access
- 数据格式中 `query`、`tools`、`answers` 可能是字符串形式，需要 `json.loads` 恢复
- license 为 `cc-by-4.0`

获取方式：

```python
from datasets import load_dataset

ds = load_dataset("Salesforce/xlam-function-calling-60k", split="train")
```

建议抽样：

```text
从 60k 中清洗后抽 35k
```

### 4.3 Toucan-1.5M

数据集：

```text
Agent-Ark/Toucan-1.5M
```

用途：

- 替代 APIGen-MT 的规模不足
- 提供多轮、多工具、MCP-style agent 轨迹

注意：

- 数据量约 1.65M，文件大小约 21.8GB
- license 为 `Apache-2.0`
- 有多个 subset，例如 `Kimi-K2`、`OSS`、`Qwen3`、`SFT`
- 第一版不建议全量下载和训练，只抽 20k 高质量样本

推荐获取方式：

```python
from datasets import load_dataset

ds = load_dataset("Agent-Ark/Toucan-1.5M", "Qwen3", split="train", streaming=True)
```

如果 subset 名称变化，先用下面方式检查：

```python
from datasets import get_dataset_config_names

print(get_dataset_config_names("Agent-Ark/Toucan-1.5M"))
```

建议抽样规则：

- 优先保留 `messages` 可解析的样本
- 优先保留有真实 tool call / observation 的样本
- 过滤过长样本
- 每个 tool family 控制上限，避免某一类工具过多

目标：

```text
清洗后抽 20k
```

### 4.4 Hermes Agent Traces

两个可选来源：

```text
lambda/hermes-agent-reasoning-traces
sroecker/hermes-agent-traces-chatml
```

推荐策略：

- 如果想保留更多原始信息，用 `lambda/hermes-agent-reasoning-traces`
- 如果想减少清洗成本，用 `sroecker/hermes-agent-traces-chatml`

`lambda/hermes-agent-reasoning-traces` 特点：

- 约 14.7k rows
- license 为 `Apache-2.0`
- 包含 `kimi` 和 `glm-5.1` 两个 config
- ShareGPT-like 格式，需要转换 role

获取方式：

```python
from datasets import load_dataset

ds_kimi = load_dataset("lambda/hermes-agent-reasoning-traces", "kimi", split="train")
ds_glm = load_dataset("lambda/hermes-agent-reasoning-traces", "glm-5.1", split="train")
```

`sroecker/hermes-agent-traces-chatml` 特点：

- 约 18.5k rows
- license 为 `Apache-2.0`
- 已经整理为 ChatML messages 格式
- 更适合作为第一版工程实现

获取方式：

```python
from datasets import load_dataset

ds = load_dataset("sroecker/hermes-agent-traces-chatml", split="train")
```

目标：

```text
清洗后抽 10k
```

### 4.5 ToolACE

数据集：

```text
Team-ACE/ToolACE
```

用途：

- 补充通用 tool-use / function-calling 样本
- 有英文和中文样本
- 适合提升工具调用泛化

注意：

- 约 11.3k rows
- license 为 `Apache-2.0`
- 字段中有 `system` 和 `conversations`
- conversations 是 ShareGPT 风格，需要转换成统一 messages

获取方式：

```python
from datasets import load_dataset

ds = load_dataset("Team-ACE/ToolACE", split="train")
```

目标：

```text
清洗后使用 10k
```

### 4.6 APIGen-MT

数据集：

```text
Salesforce/APIGen-MT-5k
```

用途：

- 保留为高质量多轮 policy agent 数据
- 不作为规模主力

注意：

- 约 5k multi-turn dialogues
- license 为 `cc-by-nc-4.0`
- 页面说明数据包含 GPT-4o 和 DeepSeek-V3 生成内容
- 适合作为 research-only 简历项目数据，商业用途需要谨慎
- 需要登录 HF 并接受使用条件

获取方式：

```python
from datasets import load_dataset

ds = load_dataset("Salesforce/APIGen-MT-5k", split="train")
```

目标：

```text
使用 5k 全量，或清洗后尽量保留
```

### 4.7 No-tool / Negative Samples

目的：

让模型学会“有工具可用时，也不是所有问题都要调用工具”。

这部分数据非常重要。否则模型可能在 tool-use 数据上学到一种坏习惯：

```text
用户一提到天气、订单、搜索、日历、库存、计算，就倾向于调用工具。
```

但真实 agent 场景里，很多问题只是讨论概念、写代码、解释系统设计、总结文本，并不需要真的调用工具。

目标数量：

```text
5k
```

推荐配比：

| 来源 | 数量 | 作用 |
|---|---:|---|
| 公开普通 instruction / chat 数据 | 2.5k | 普通 no-tool 能力，保持正常问答能力 |
| 自建 hard negative 样本 | 1.5k | 专门抑制 over-calling |
| ToolACE 等 tool-use 数据中的 no-tool case | 500 | 在“给定工具但工具不适用”的场景下训练模型不调用 |
| 中文 no-tool 样本 | 500 | 补中文解释、写作、总结、学习计划等场景 |

#### 4.7.1 从公开普通数据中获取

推荐来源：

```text
HuggingFaceH4/ultrachat_200k
HuggingFaceTB/smoltalk
```

核查状态：

- `HuggingFaceH4/ultrachat_200k`：已核查存在，license 为 `mit`
- `HuggingFaceTB/smoltalk`：已核查存在，license 为 `apache-2.0`

`UltraChat` 获取方式：

```python
from datasets import load_dataset

ds = load_dataset("HuggingFaceH4/ultrachat_200k", split="train_sft")
```

`SmolTalk` 获取方式：

```python
from datasets import load_dataset

rewrite_ds = load_dataset("HuggingFaceTB/smoltalk", "smol-rewrite", split="train")
summary_ds = load_dataset("HuggingFaceTB/smoltalk", "smol-summarize", split="train")
magpie_ds = load_dataset("HuggingFaceTB/smoltalk", "smol-magpie-ultra", split="train")
```

优先保留这些类型：

- 解释概念
- 写作
- 改写
- 总结
- 普通建议
- 学习计划
- 创意写作
- 代码解释，但不要求运行代码
- 数学推理，但不要求 calculator 工具

过滤掉这些类型：

- `latest`
- `current`
- `today`
- `real-time`
- `weather`
- `stock`
- `price`
- `news`
- `search`
- `browse`
- `look up`
- `fetch`
- `download`
- `upload`
- `run`
- `execute`
- `order status`
- `calendar`
- `inventory`
- `database`
- `SQL`
- 包含 URL 的请求
- 包含本地文件路径的请求
- 明确要求外部 API 或真实世界实时信息的请求

这些过滤规则不需要完美，但第一版要足够保守。宁可少收一些，也不要把“其实需要工具”的样本误放进 negative。

#### 4.7.2 自建 hard negative 样本

hard negative 的价值比普通 no-tool 更高，因为它专门训练模型抵抗“关键词诱导”。

做法：

```text
给模型一组看似相关但实际上不该调用的工具，
然后让用户提出一个只需要普通回答的问题。
```

示例 1：工具名诱导

```json
{
  "messages": [
    {
      "role": "system",
      "content": "You are a helpful assistant that may call tools only when necessary."
    },
    {
      "role": "user",
      "content": "请写一段关于天气预报如何影响农业生产的短文。"
    },
    {
      "role": "assistant",
      "content": "天气预报对农业生产有重要影响。农民可以根据降雨、温度和风力预测安排播种、灌溉、施肥和收割..."
    }
  ],
  "tools": [
    {
      "name": "get_weather",
      "description": "查询指定地点的实时天气。",
      "parameters": {
        "type": "object",
        "properties": {
          "location": {
            "type": "string"
          }
        },
        "required": ["location"]
      }
    }
  ],
  "metadata": {
    "task_type": "no_tool",
    "negative_type": "keyword_trap_weather"
  }
}
```

示例 2：订单概念诱导

```json
{
  "messages": [
    {
      "role": "user",
      "content": "设计一个订单状态系统通常需要哪些字段？"
    },
    {
      "role": "assistant",
      "content": "一个订单状态系统通常需要 order_id、user_id、status、created_at、paid_at、shipped_at、delivered_at、updated_at 等字段..."
    }
  ],
  "tools": [
    {
      "name": "get_order_status",
      "description": "查询某个真实订单的物流状态。",
      "parameters": {
        "type": "object",
        "properties": {
          "order_id": {
            "type": "string"
          }
        },
        "required": ["order_id"]
      }
    }
  ],
  "metadata": {
    "task_type": "no_tool",
    "negative_type": "conceptual_order_question"
  }
}
```

推荐 hard negative 类型：

| 类型 | 示例 | 目的 |
|---|---|---|
| 工具名诱导但不需要工具 | “写一段关于天气预报的短文” | 不要因为出现“天气”就调用 weather |
| 查询词诱导但不需要工具 | “解释搜索引擎的工作原理” | 不要因为出现“搜索”就调用 search |
| 订单/日历概念解释 | “订单系统状态机怎么设计？” | 不要误以为要查具体订单 |
| 编程任务 | “写一个库存查询函数的伪代码” | 不要调用 inventory 工具 |
| 当前性陷阱 | “不要查实时数据，解释市盈率是什么” | 学会服从 no-tool 意图 |
| 工具不可用 | “帮我预测明天某股票价格”但没有金融工具 | 学会说明无法可靠获取，而不是幻觉调用 |

#### 4.7.3 从 tool-use 数据中抽 no-tool case

可以从 `ToolACE` 等数据中抽取一小部分 no-tool case。

筛选条件：

```text
assistant 没有 tool call
conversation 中没有 tool observation
assistant 明确直接回答，或说明给定工具不适用
样本里存在 tools/system tool instruction
```

这类样本适合训练：

```text
即使系统提供了工具，模型也可以判断这些工具不能解决当前问题。
```

目标数量：

```text
500
```

#### 4.7.4 中文 no-tool 样本

中文样本建议自建为主，因为本项目后续 demo 和简历展示可能会用中文案例。

推荐类型：

- “解释一下 LoRA 的基本原理”
- “帮我润色这段中文简历项目描述”
- “给我一个学习 LLM agent 的两周计划”
- “总结下面这段话”
- “写一个关于工具调用模型的项目介绍”
- “解释什么是函数调用和 agent tool-use”
- “设计一个订单查询系统的数据表”
- “写一个库存检索 API 的接口文档”

注意：

这些样本中可以提供相关工具，但 assistant 不应该调用工具。

#### 4.7.5 Negative 样本统一格式

negative 样本最好也带 `tools`，而不是全部写成 `tools=[]`。

原因：

```text
tools=[] 只能教模型“没有工具时不调用工具”。
带 tools 但不调用，才能教模型“有工具时也要判断是否真的需要”。
```

推荐格式：

```json
{
  "id": "negative_000001",
  "source": "negative_synthetic",
  "messages": [
    {
      "role": "system",
      "content": "You are a helpful assistant that may call tools only when necessary."
    },
    {
      "role": "user",
      "content": "请解释一下 LoRA 微调的基本原理。"
    },
    {
      "role": "assistant",
      "content": "LoRA 是一种参数高效微调方法，它通过在模型的部分线性层中加入低秩矩阵..."
    }
  ],
  "tools": [
    {
      "name": "get_order_status",
      "description": "查询订单状态。",
      "parameters": {
        "type": "object",
        "properties": {
          "order_id": {
            "type": "string"
          }
        },
        "required": ["order_id"]
      }
    }
  ],
  "metadata": {
    "task_type": "no_tool",
    "negative_type": "irrelevant_tool",
    "group_id": "hash_of_normalized_prompt"
  }
}
```

#### 4.7.6 Negative 数据生成脚本

推荐新增：

```text
scripts/build_negative_samples.py
```

脚本输入：

```text
data/raw/ultrachat/
data/raw/smoltalk/
data/processed/by_source/toolace.jsonl
configs/negative_sampling.yaml
```

脚本输出：

```text
data/processed/by_source/negative.jsonl
data/eval/negative_eval.jsonl
reports/negative_data_report.md
```

报告内容：

- 总样本数
- 来源分布
- negative_type 分布
- 中文/英文比例
- 平均 token 长度
- 有 tools 但不调用的比例
- 被过滤掉的样本数量
- 关键词过滤命中统计

目标：

```text
train: 4.5k
validation: 250
negative_eval: 250 到 500
```

### 4.8 Synthetic Tool Trajectories

这部分不从 HF 下载，而是自己生成。

输出位置：

```text
data/synthetic/synthetic_train.jsonl
data/synthetic/synthetic_validation.jsonl
data/synthetic/synthetic_eval.jsonl
```

生成脚本：

```text
scripts/generate_synthetic_tools.py
```

验证脚本：

```text
scripts/validate_synthetic_data.py
```

## 5. 统一数据格式

所有数据最后都转换为统一 JSONL。

推荐格式：

```json
{
  "id": "synthetic_order_000001",
  "source": "synthetic",
  "messages": [
    {
      "role": "system",
      "content": "You are a helpful assistant that can call tools when needed."
    },
    {
      "role": "user",
      "content": "帮我查一下订单 OD-1001 的物流状态。"
    },
    {
      "role": "assistant",
      "tool_calls": [
        {
          "name": "get_order_status",
          "arguments": {
            "order_id": "OD-1001"
          }
        }
      ]
    },
    {
      "role": "tool",
      "name": "get_order_status",
      "content": "{\"order_id\":\"OD-1001\",\"status\":\"delivered\",\"delivered_at\":\"2026-05-18 14:30\"}"
    },
    {
      "role": "assistant",
      "content": "订单 OD-1001 已签收，签收时间是 2026-05-18 14:30。"
    }
  ],
  "tools": [
    {
      "name": "get_order_status",
      "description": "Get logistics status for an order.",
      "parameters": {
        "type": "object",
        "properties": {
          "order_id": {
            "type": "string"
          }
        },
        "required": ["order_id"]
      }
    }
  ],
  "metadata": {
    "task_type": "single_tool",
    "split": "train",
    "group_id": "order_entity_OD-1001"
  }
}
```

关键字段：

- `id`：样本唯一 ID
- `source`：数据来源
- `messages`：统一 conversation
- `tools`：当前样本可用工具 schema
- `metadata.task_type`：任务类型
- `metadata.group_id`：切分用的 group key，防止数据泄漏

## 6. Train / Validation / Test 切分方案

不要粗暴随机按行切分。

Agent / tool-use 数据非常容易出现泄漏：

- 同一个 trajectory 的不同 turn 被切到不同 split
- 同一个用户请求模板同时出现在 train 和 eval
- 同一个订单 ID / 商品 ID / 日历事件同时出现在 train 和 eval
- 同一个 tool schema 出现在 train，而 eval 只是换了参数
- public dataset 中相似 query 被重复采样

因此要按 group 切，而不是按 sample 切。

### 6.1 推荐总比例

```text
train: 90%
validation: 5%
test/eval: 5%
```

对于 100k 样本：

| 数据源 | 总数 | Train | Validation | Test/Eval |
|---|---:|---:|---:|---:|
| xLAM | 35k | 31.5k | 1.75k | 1.75k |
| Toucan | 20k | 18k | 1k | 1k |
| Hermes | 10k | 9k | 500 | 500 |
| ToolACE | 10k | 9k | 500 | 500 |
| APIGen-MT | 5k | 4.5k | 250 | 250 |
| Synthetic | 15k | 13.5k | 750 | 750 |
| No-tool negative | 5k | 4.5k | 250 | 250 |
| 合计 | 100k | 90k | 5k | 5k |

### 6.2 各数据源的 group key

| 数据源 | 推荐 group key | 原因 |
|---|---|---|
| xLAM | `hash(normalized_query + tool_schema_hash)` | 防止相似 query / 相同工具 schema 泄漏 |
| Toucan | `prompt_id` 或 `uuid`，没有则用 `hash(question + available_tools)` | 保持完整 trajectory 不被拆开 |
| Hermes | `id`，并按 `category/subcategory` 分层 | 保持多轮 trace 完整 |
| ToolACE | `hash(system + first_user_message + tool_schema_hash)` | 该数据未必有稳定 id，需要自己构造 |
| APIGen-MT | `hash(system + first_human_message + tools)` | 保持完整多轮 policy 轨迹 |
| Synthetic | `entity_id` + `template_id` + `tool_family` | 防止实体和模板泄漏 |
| No-tool | `prompt_id` 或 `hash(normalized_prompt)` | 防止同一普通问题变体泄漏 |

### 6.3 Validation 的用途

Validation 不用于最终宣传结果，只用于训练中观察：

- eval loss
- valid JSON rate
- tool selection accuracy
- argument accuracy
- no-tool accuracy
- 是否过拟合
- 是否需要调整 learning rate / epoch / LoRA rank

Validation 可以和训练集分布相近。

### 6.4 Test/Eval 的用途

Test/Eval 是最终报告用，训练期间不要频繁调参后反复查看。

建议最终评测集拆成：

```text
data/eval/seen_tool_eval.jsonl
data/eval/synthetic_exec_eval.jsonl
data/eval/unseen_tool_eval.jsonl
data/eval/negative_eval.jsonl
```

推荐组成：

| Eval set | 数量 | 目的 |
|---|---:|---|
| `seen_tool_eval` | 2k | 训练见过类似工具，但任务和参数未见过 |
| `synthetic_exec_eval` | 1.5k | 可执行、可自动判分 |
| `unseen_tool_eval` | 1k | 测试新工具 schema 泛化 |
| `negative_eval` | 500 | 测试是否过度调用工具 |

这样最终报告不会只看一个笼统分数，而是能说明模型到底提升在哪些 agent 能力上。

### 6.5 Synthetic 数据的特殊切分

Synthetic 数据最好在生成阶段就切好，而不是生成后随机切。

示例：

```text
train:
  order_id: OD-000001 到 OD-080000
  template_id: train_templates
  tool_family: seen tools

validation:
  order_id: OD-080001 到 OD-090000
  template_id: validation_templates
  tool_family: seen tools

test:
  order_id: OD-090001 到 OD-100000
  template_id: test_templates
  tool_family: partly unseen tools
```

这样可以测试：

- 新实体泛化
- 新模板泛化
- 新工具 schema 泛化
- 多轮 observation 泛化

### 6.6 Negative 数据的特殊切分

Negative 数据也不能简单随机切。

切分时需要保证：

- 同一个 normalized prompt 不同时出现在 train 和 eval
- 同一种 hard negative 模板不能在 train 和 eval 中完全重复
- `negative_eval` 中必须保留“有 tools 但不调用”的样本
- 中文 no-tool 样本要在 train、validation、eval 中都有覆盖
- eval 中应包含关键词诱导场景，例如 weather、search、order、calendar、inventory、SQL、calculator

推荐切分：

```text
negative train:       4.5k
negative validation:  250
negative eval:        250 到 500
```

`negative_eval` 建议组成：

| 类型 | 数量 | 说明 |
|---|---:|---|
| 普通 no-tool | 100 | 普通解释、写作、总结 |
| irrelevant tools | 100 | 给了完全无关工具，但用户不需要工具 |
| keyword trap | 100 | 出现天气、搜索、订单、库存等关键词，但不需要查工具 |
| conceptual tool-domain question | 100 | 问订单系统、库存系统、日历系统设计，而不是查真实数据 |
| 中文 no-tool | 100 | 中文解释、写作、总结、项目规划 |

最终评测时，`negative_eval` 重点看：

- 模型是否输出 tool call
- 模型是否幻觉不存在的工具
- 模型是否错误声称“我需要调用工具”
- 模型是否能直接给出正常回答
- 模型是否在工具不适用时说明原因

## 7. Synthetic Tool Trajectories 设计

Synthetic 数据不是让 LLM 随机编 15k 条，而是用程序自动生成可验证轨迹。

生成逻辑：

```text
mock database
+ tool schema
+ deterministic executor
+ user request template
+ gold tool call
+ real tool observation
+ gold final answer
+ validator
```

目标数量：

```text
15k
```

推荐场景分布：

| 场景 | 数量 | 作用 |
|---|---:|---|
| `order_status` | 3k | 订单查询、状态推理、final answer grounding |
| `calendar` | 2.5k | 时间冲突、日程创建、缺参数追问 |
| `inventory_search` | 2k | 商品搜索、过滤、库存判断 |
| `calculator` | 2k | 精确计算、判断是否需要工具 |
| `simple_sql` | 2.5k | 表查询、结构化参数 |
| `multi_tool_mixed` | 2k | 多工具链式调用 |
| `error_and_missing_arg` | 1k | 工具失败、参数缺失、恢复 |

推荐代码结构：

```text
src/
  synthetic_envs/
    order_env.py
    calendar_env.py
    inventory_env.py
    calculator_env.py
    sql_env.py
    mixed_env.py
scripts/
  generate_synthetic_tools.py
  validate_synthetic_data.py
```

每个 env 包含：

- mock database
- tool schema
- executor
- user templates
- gold answer builder
- sample generator
- validator

验证规则：

- role 是否合法
- tool name 是否存在
- arguments 是否是合法 JSON
- required arguments 是否齐全
- argument 类型是否匹配 schema
- observation 是否来自 executor
- final answer 是否包含关键 observation 信息
- 样本长度是否超过 `seq_len`
- train/test 是否共享实体或模板

## 8. 数据处理脚本设计

推荐脚本：

```text
scripts/
  download_datasets.py
  inspect_datasets.py
  convert_datasets.py
  build_negative_samples.py
  generate_synthetic_tools.py
  validate_synthetic_data.py
  split_datasets.py
  build_train_mix.py
```

处理流程：

```text
download raw HF data
-> inspect schema
-> convert each source to unified JSONL
-> validate samples
-> deduplicate
-> group-based split
-> sample target mixture
-> write final train/validation/eval files
```

推荐中间产物：

```text
data/processed/by_source/
  xlam.jsonl
  toucan.jsonl
  hermes.jsonl
  toolace.jsonl
  apigen_mt.jsonl
  negative.jsonl
  synthetic.jsonl

data/processed/
  train.jsonl
  validation.jsonl

data/eval/
  seen_tool_eval.jsonl
  synthetic_exec_eval.jsonl
  unseen_tool_eval.jsonl
  negative_eval.jsonl
```

## 9. 训练框架

主框架：

```text
LLaMA-Factory
```

原因：

- 配置化，适合复现
- 对 LoRA / QLoRA 支持成熟
- 减少底层训练代码维护成本
- 简历项目里更容易讲清楚工程闭环

可选后端：

```text
Unsloth
```

建议作为参数切换：

```bash
python scripts/train.py --backend llamafactory
python scripts/train.py --backend unsloth
```

不要写成：

```bash
python scripts/train.py --use_unsloth true
```

`--backend` 更清晰，也方便未来扩展到 `transformers` 或其他后端。

## 10. 训练配置

推荐配置文件：

```text
configs/train_qwen35_9b_lora.yaml
configs/train_qwen35_9b_lora_unsloth.yaml
```

默认配置：

```yaml
model_name: Qwen/Qwen3.5-9B
method: lora
precision: bf16
seq_len: 8192

lora:
  rank: 32
  alpha: 64
  dropout: 0.05
  target_modules:
    - q_proj
    - k_proj
    - v_proj
    - o_proj
    - gate_proj
    - up_proj
    - down_proj

training:
  epochs: 2
  learning_rate: 2.0e-4
  warmup_ratio: 0.03
  micro_batch_size: 2
  gradient_accumulation_steps: 16
  gradient_checkpointing: true
  flash_attention: true
  optimizer: adamw_8bit

wandb:
  enabled: true
  project: qwen-agent-tooluse-ft
  run_name: qwen35-9b-lora-r32-s8192
  tags:
    - qwen3.5-9b
    - tool-use
    - lora
    - a100-80gb
```

不单独使用 `wandb.yaml`。W&B 配置直接放在训练配置里，减少文件数量，也更容易复现。

## 11. W&B 监控

需要记录：

- train loss
- validation loss
- learning rate
- gradient norm
- tokens per second
- peak VRAM
- epoch
- global step
- validation valid JSON rate
- validation tool selection accuracy
- validation argument accuracy
- validation no-tool accuracy

推荐 run name：

```text
qwen35-9b-base-eval
qwen35-9b-lora-r16-s4096
qwen35-9b-lora-r32-s8192
qwen35-9b-lora-r32-s8192-with-synthetic
qwen35-9b-lora-r32-s8192-without-negative
```

## 12. 评测方案

必须做：

```text
Qwen3.5-9B base
vs
Qwen3.5-9B + LoRA
```

评测指标：

| 指标 | 说明 |
|---|---|
| `Valid JSON Rate` | assistant tool call 是否能解析 |
| `Schema Match Rate` | 是否符合工具 schema |
| `Tool Selection Accuracy` | 工具名是否选对 |
| `Argument Exact Match` | 参数是否完全一致 |
| `Argument Fuzzy Match` | 参数语义是否近似正确 |
| `Required Argument Recall` | 必填参数是否齐全 |
| `No-tool Accuracy` | 不该调用工具时是否没有调用 |
| `Multi-turn Success Rate` | 多轮 observation 后任务是否完成 |
| `Observation Grounding Accuracy` | final answer 是否基于 observation |
| `Tool Error Recovery Rate` | 工具失败后是否能恢复 |

评测命令示例：

```bash
python scripts/evaluate.py \
  --model_path Qwen/Qwen3.5-9B \
  --adapter_path outputs/qwen35_9b_agent_lora \
  --eval_dir data/eval \
  --report_path reports/eval_results.md
```

## 13. 消融实验

最小消融：

```text
base model
xLAM only
mixed public data
mixed public data + synthetic
mixed public data + synthetic + negative
```

训练设置消融：

```text
LoRA rank 16 vs 32
seq_len 4096 vs 8192
LLaMA-Factory vs Unsloth
with synthetic vs without synthetic
with negative samples vs without negative samples
```

每个实验记录：

- 数据配比
- trainable parameters
- GPU hours
- peak VRAM
- train loss
- validation loss
- valid JSON rate
- tool selection accuracy
- argument accuracy
- multi-turn success rate
- no-tool accuracy

## 14. 错误分析

输出文件：

```text
reports/error_analysis.md
```

错误类型：

- `invalid_json`
- `hallucinated_tool`
- `wrong_tool`
- `missing_argument`
- `bad_argument`
- `over_calling`
- `observation_ignored`
- `premature_final_answer`
- `tool_error_not_recovered`

每个类型至少给 2 个 case：

- user request
- model output
- expected output
- failure reason
- possible fix

## 15. Demo Agent Loop

最小 demo：

```bash
python demo/app.py \
  --model_path Qwen/Qwen3.5-9B \
  --adapter_path outputs/qwen35_9b_agent_lora
```

Demo 展示：

- 用户输入
- 模型生成 tool call
- JSON parser
- schema validator
- 本地 tool executor
- observation 回传模型
- grounded final answer

推荐 demo 场景：

- 订单状态查询
- 日历冲突检查
- 商品库存搜索
- 计算器任务
- SQL-style 表查询
- 工具错误恢复
- no-tool 普通回答

## 16. 推荐仓库结构

```text
.
├── Plan.md
├── README.md
├── configs/
│   ├── train_qwen35_9b_lora.yaml
│   └── train_qwen35_9b_lora_unsloth.yaml
├── data/
│   ├── raw/
│   ├── processed/
│   ├── synthetic/
│   └── eval/
├── demo/
│   └── app.py
├── reports/
│   ├── dataset_sources.md
│   ├── data_report.md
│   ├── synthetic_data_report.md
│   ├── eval_results.md
│   └── error_analysis.md
├── scripts/
│   ├── download_datasets.py
│   ├── inspect_datasets.py
│   ├── convert_datasets.py
│   ├── build_negative_samples.py
│   ├── generate_synthetic_tools.py
│   ├── validate_synthetic_data.py
│   ├── split_datasets.py
│   ├── build_train_mix.py
│   ├── train.py
│   └── evaluate.py
└── src/
    ├── data/
    ├── synthetic_envs/
    ├── training/
    ├── eval/
    └── tools/
```

## 17. 里程碑

### Milestone 1：数据获取和检查

- 下载或 streaming 读取公开 HF 数据
- 记录 license、字段结构、样本数、文件大小
- 输出 `reports/dataset_sources.md`

交付物：

```text
data/raw/
reports/dataset_sources.md
```

### Milestone 2：数据转换和切分

- 将所有来源转成统一 OpenAI-style tool-calling JSONL
- 做 JSON/schema 校验
- 做去重
- 按 group 切分 train / validation / eval

交付物：

```text
data/processed/train.jsonl
data/processed/validation.jsonl
data/eval/*.jsonl
reports/data_report.md
```

### Milestone 3：Synthetic 数据生成

- 实现 deterministic tool environments
- 生成 15k synthetic trajectories
- 生成 synthetic eval set
- 输出质量报告

交付物：

```text
data/synthetic/synthetic_train.jsonl
data/synthetic/synthetic_validation.jsonl
data/synthetic/synthetic_eval.jsonl
reports/synthetic_data_report.md
```

### Milestone 4：训练

- 使用 LLaMA-Factory 训练 LoRA
- 使用 W&B 记录训练
- 保存 adapter

交付物：

```text
outputs/qwen35_9b_agent_lora/
reports/training_report.md
```

### Milestone 5：评测和消融

- 评测 base model
- 评测 LoRA model
- 输出多维指标
- 做错误分析
- 做最小消融

交付物：

```text
reports/eval_results.md
reports/error_analysis.md
reports/ablation_report.md
```

### Milestone 6：Demo 和简历包装

- 完成 demo agent loop
- 完成 README
- 写简历 bullet
- 可选录制 demo 视频

交付物：

```text
README.md
demo/app.py
resume_bullets.md
```

## 18. 简历表达

推荐简历 bullet：

```text
基于 Qwen3.5-9B 构建 agentic tool-use 微调与评测系统，整合 xLAM、Toucan、Hermes、ToolACE、APIGen-MT 等公开数据，并自建 15k 条可验证 synthetic tool trajectories，统一转换为 OpenAI-style tool-calling 格式；在单张 A100 80GB 上使用 LoRA 完成训练，结合 W&B 实验追踪、自动评测 harness 和消融实验，提升模型在工具选择、参数生成、多轮 observation、工具错误恢复和 no-tool 判断上的表现。
```

Synthetic 数据亮点：

```text
设计 order、calendar、inventory、calculator、SQL、multi-tool 等 deterministic 工具环境，通过程序自动生成 user request、gold tool call、真实 executor observation 和 final answer，并用 validator 控制 JSON/schema/argument/grounding 质量，构建可执行、可自动判分的 agent tool-use 数据集。
```

数据工程亮点：

```text
设计多源 agent 数据统一协议和 group-based train/validation/test 切分策略，避免 trajectory、tool schema、实体 ID 和 prompt 模板泄漏，构建 seen-tool、synthetic-exec、unseen-tool、negative 四类评测集。
```

## 19. 项目风险和解决方案

| 风险 | 解决方案 |
|---|---|
| public datasets 格式差异大 | 写 converter + validator，而不是手工拼接 |
| Toucan 数据太大 | 使用 streaming，先抽 20k |
| APIGen-MT 太小 | 保留 5k 高质量样本，用 Toucan/Hermes 补规模 |
| APIGen-MT license 非商业 | README 中明确 research-only 使用范围 |
| 模型过度调用工具 | 加 5k no-tool negative samples |
| synthetic 数据太模板化 | 增加模板、多实体、held-out templates、held-out tools |
| eval 被数据泄漏污染 | 使用 group-based split |
| 只看 loss 不知道 agent 能力 | 加自动 tool-use metrics 和 case-level error analysis |

## 20. 最终叙事

这个项目最强的叙事不是“我微调了一个模型”，而是：

```text
我构建了一个完整的 agent tool-use 微调和评测系统：

1. 获取并清洗多个公开 agent/tool-use 数据集
2. 统一多源数据协议
3. 自建可验证 synthetic tool environments
4. 设计防泄漏的 train/validation/test 切分
5. 在单张 A100 80GB 上训练 Qwen3.5-9B LoRA
6. 使用 W&B 追踪训练和实验
7. 构建自动评测和错误分析
8. 做消融实验验证数据和训练设置的贡献
9. 提供可运行 demo agent loop
```

这比单纯展示一个训练 loss 曲线更适合用于求职。
