# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.
这是一个独立项目，不继承父目录的 CLAUDE.md。

## 项目目的
基于 Qwen3.5-9B 构建 agentic tool-use 微调与评测系统。整合多个公开 tool-use/function-calling 数据集 + 自建 15k 可验证 synthetic tool trajectories，统一转换为 OpenAI-style tool-calling JSONL 格式，在单张 A100 80GB 上用 LoRA 训练，提升工具选择、参数生成、多轮 observation、错误恢复和 no-tool 判断能力。完整设计方案见 `Plan.md`。

## 环境
```bash
conda activate AgentToolUse
```
- 模型：`models/Qwen3.5-9B`（已本地下载）
- 训练框架：LLaMA-Factory（已安装）


## 硬件约束
- 单卡 A100 80GB，需为其他用途预留空间
- 训练配置：见 `configs/` 目录下的 YAML 文件

## 运行建议
开发环境为 SSH 连接的远程主机，本地编码。训练、数据处理等耗时脚本用 tmux 运行，避免 SSH 断连导致中断：
```bash
tmux new -s train
python scripts/train.py --config configs/xxx.yaml
# Ctrl+B D 脱离，tmux attach -t train 重新连接
```

## 数据构成
目标 100k samples，由 7 个公开数据集 + 自建 synthetic + no-tool negative 组成。全部已下载、转换、切分完成（train 94k, val 5k, eval 4.25k）。详细数据源、路径、格式、切分策略见 `data/README.md`。

## 目录结构
```
configs/          # 训练配置 YAML
data/             # 数据（gitignore）
  raw/            # 原始下载
  processed/      # 清洗后统一格式
  synthetic/      # 自动生成（已完成 15k）
  eval/           # 评测集
models/           # 模型权重（gitignore）
scripts/          # 数据处理和训练脚本
  generate_synthetic_tools.py  # 合成数据生成
  validate_synthetic_data.py   # 数据验证
src/
  synthetic_envs/ # 7 个合成工具环境
demo/             # demo agent loop
reports/          # 实验报告
```

## 常用命令示例
```bash
# 训练（LLaMA-Factory）示例
python scripts/train.py --config configs/train_qwen35_9b_lora.yaml
# 评测示例
python scripts/evaluate.py --config configs/eval_qwen35_9b.yaml
```
脚本统一使用 `--config <yaml_path>` 方式传参，配置与命令分离。

## 切分策略
按 group 切分（非随机按行），比例 90/5/5，防止数据泄漏。详见 `data/README.md`。

## git 管理
需要网络代理才能同步 GitHub：
```bash
export http_proxy=http://127.0.0.1:1082
export https_proxy=http://127.0.0.1:1082
```
`models/`、`data/` 均在 `.gitignore` 中，不纳入版本控制。