# LLM Data Governance — Engineering Edition

基于 Data-Juicer **v1.6.3** 的纯文本后训练数据治理扩展。
自研代码位于 `custom_pipeline/`；上游源码和 `LICENSE` 保持不变。
本项目不是新的训练框架，也不宣称已经证明治理提高模型泛化能力。

## 推荐入口

在仓库根目录、WSL 原生虚拟环境中执行：

```bash
source "$HOME/.virtualenvs/data-juicer-clean/bin/activate"
python -m custom_pipeline govern \
  --input /path/to/input.jsonl --schema sft \
  --output-root "$HOME/data-governance-output/run-001"
```

`--schema` 支持 `sft / dpo / rlvr`。默认先使用上游规则 PII 脱敏，
再进行字段校验、Prompt 精确 MD5 去重及 MinHash 去重。
`--no-minhash` 仅关闭近重复去重。少于五个空白分词的短 Prompt（含多数中文句子）
只做精确去重，避免空 shingle 误聚类。PII 若更改代码、单测、真值或代码块，
保守隔离为 `pii_code_or_verifier_requires_review`，不自动声称改写后任务等价。
运行时缺包禁止自动安装。输出目录必须为空，坏 JSON 直接报错，
不会静默丢行。输入和输出可能含敏感数据，应置于受控本地目录。

输出：

- `cleaned.jsonl`：保留的训练记录，去除已知合成审计标签。
- `quarantine.jsonl`：规则拒绝/重复记录和原因，保留输入行号用于追溯。
- `decisions.jsonl`：每条记录的决定和输入行号。
- `audit.json`：输入哈希、留存漏斗、拒绝原因、PII 变化数、输出哈希。
- `AUDIT_REPORT.md`：人类可读的范围和边界。

相同输入、环境和参数产生相同输出；审计文件不写时间戳和本机路径。

## 三态输入契约

- **SFT**：`messages` 为 user/assistant 交替，允许首条 system；回复非空。
  可选 `code_language: python` 和 `code` 字段做 AST 语法检查。
- **DPO**：字符串 `prompt/chosen/rejected`，有限数值
  `chosen_score/rejected_score`；不同答案、对称字符长度比 ≤ 1.5，Margin ≥ 0.2。
- **RLVR**：字符串 `prompt`，`task_type: math|code`；数学 `ground_truth`
  需要可抽取答案；代码 `tests` 为非空 Python 断言字符串列表，可选 `solution`。
  可选 `pass_rate` 在闭区间 [0.1, 0.9]。

## 已知边界

- Prompt 去重保留首个代表，可能删除合法同题多解；请保留隔离集审核。
- PII 为规则启发式，不保证检出全部隐私；隔离集也不能直接公开。
- AST 合法不代表代码正确，治理入口从不执行业务代码。
- 主入口是基础规则治理，不调用 API/GPU，不执行 L2 语义或 L3 IFD。
- 目前主要使用合成受控语料验证，不声称已经达到生产级泛化效果。

## 实验模块（非默认主入口）

- L0：纯文本引擎与融合吞吐/内存基准。
- L1：SFT/DPO/RLVR 校验及上游 PII、MD5、MinHash。
- L2：Prompt-only 8-gram、固定 ONNX embedding、本地规则复核。
  多域压测整体 Precision 0.717、Recall 0.633、硬负例 FPR 0.5，
  本地复核不足以作为跨域最终裁判。DeepSeek 真题对照已暂停。
- L3：ONNX GPT-2 IFD 与 Repr Filter、Vendi/Partition Entropy，
  实验为合成模板集，不直接证明数据价值。
- L4：三组真实 QLoRA 及 10 题 GSM8K gate 重放已归档。
  A 注入静态评测题、监督 token 不相等、C 未经过完整 L2，
  因此不是严格的治理因果消融。停止追加训练和 GPU 评测。

L4 档案：`custom_pipeline/evidence/stage5_l4/archived_engineering_v1/`。
历史阶段材料保留不覆写，不能把旧样例的“passed”理解成科学验收通过。

## 测试与环境

```bash
python -m unittest discover -s custom_pipeline/tests -v
```

基础环境：`custom_pipeline/requirements-stage2.lock`；
可选 ONNX 实验环境：`custom_pipeline/requirements-stage4.lock`。
虚拟环境必须建在 WSL 原生文件系统，禁止在治理环境安装 Torch/Ray/Spark。
项目一 GPU 训练环境物理隔离，已完成实验不需要重训。

## 合规与发布

上游 Apache-2.0，保留上游 `LICENSE`，项目来源见 `NOTICE`。
发布代码、配置、小型测试和脱敏指标；不发布密钥、模型/adapter权重、
本机数据库、运行缓存或未经审计的隔离数据。实验不足和负向结果与实现一起保留。
