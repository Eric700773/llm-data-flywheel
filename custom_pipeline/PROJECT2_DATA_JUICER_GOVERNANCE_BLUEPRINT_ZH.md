# 对当前项目二（Data-Juicer v1.6.3）的原生盘点与去重、纠偏、补优评审

基于以上一手工程与科研标准，我们先对 datajuicer/data-juicer v1.6.3（2026-11-24 发布，7.3k★，Apache-2.0）面向纯文本后训练治理的原生能力与真实短板进行源码级盘点：

| 治理维度 | Data-Juicer v1.6.3 原生已有能力（可直接复用） | 纯文本后训练与防刷榜场景的真实缺口 |
| --- | --- | --- |
| 执行与性能底座 | NestedDataset、FusedSequentialBatchOp 算子融合（v1.5.4，官方文档称可提速 2×–10×）、外部算子插件 load_op_plugins()（v1.5.5）、有界堆选择器与分块词频/MinHash 低内存优化（v1.6.3）、OpenAI/LiteLLM API 后端（v1.6.0） | 默认 Executor 会急切导入 Ray，无模型算子末尾 free_models() 会尝试安装 Torch（项目二阶段 1 已通过白名单纯文本 Runner 妥善规避） |
| 基础清洗与 PII 脱敏 | text_length_filter、words_num_filter、character_repetition_filter、word_repetition_filter、language_id_score_filter、clean_html_mapper、WhitespaceNormalizationMapper、pii_redaction_mapper（v1.6.2/v1.6.3 已覆盖 JWT、国际电话、MAC、IPv6、飞书/钉钉 ID 及键值密钥） | 缺少面向 SFT/DPO/RLVR 的结构化 Schema 健壮性校验（多轮角色交替、空回复、Python AST 语法与代码可执行性校验） |
| 多级去重 | document_deduplicator（精确 MD5）、document_line_deduplicator（跨文档高频样板行去重，v1.5.2）、document_minhash_deduplicator、document_simhash_deduplicator | 缺少面向后训练的字段感知去重（仅对 prompt 去重以避免误删同题多解，并避免误删代码/JSON 高频语法行） |
| 质量、难度与多样性精选 | perplexity_filter、llm_perplexity_filter、llm_quality_score_filter、llm_difficulty_score_filter、llm_task_relevance_filter、instruction_following_difficulty_filter（GPU Beta，原生支持 IFD）、text_embd_similarity_filter、topk_specified_field_selector、Agent Data Quality Toolkit（v1.5.2，含 bad-case HTML 报告） | 1. 原生 IFD 依赖重型 GPU/Torch 环境，缺少基于极小代理模型（如 GPT-2 125M / ONNX）的 Superfiltering 低资源适配；2. 缺少 DEITA 式贪心多样性精选（Repr Filter） 与 Vendi Score / Partition Entropy 谱多样性审计；3. 缺少 DPO 偏好对治理（chosen/rejected 长度比 ≤ 1.5、Margin 过滤）与 RLVR 可验证性/Pass-Rate 难度过滤 |
| 去污染（防刷榜） | benchmark_contamination_filter（v1.6.3 新增，Text CPU Beta）：支持对 JSONL/JSON/TXT 参考基准集做字符或词级 n-gram 重叠过滤 | 1. 仅表层 n-gram，对改写与跨语言泄露失明；2. 非 Prompt-Only 粒度；3. 缺乏数据集级 2% 告警与可追溯对照证据报告 |
| 质量证明与闭环消融 | 独立扩展仓库 data-juicer-sandbox 提供了多模态 Probe-Analyze-Refine 框架 | 在本项目轻量化纯文本收敛形态下，缺少面向 RTX 4060 8GB 的低成本单算子池与等预算 QLoRA 消融验收脚本 |

据此，对当前项目二的规划与技术决策提出以下去重、纠偏、补优评审意见：

## 一、去重：直接复用原生能力，剥离预训练重型冗余

在算子实现上，项目二应严格避免重复开发 data-juicer v1.6.3 已经成熟且做了低内存优化的原生算子——包括精确 MD5 去重（document_deduplicator）、近似 MinHash 去重（document_minhash_deduplicator）、基础长度与字符重复过滤、企业级 PII 与密钥脱敏（pii_redaction_mapper）、算子融合（FusedSequentialBatchOp）以及表层 n-gram 污染初筛（benchmark_contamination_filter），通过阶段 1 已验证的白名单 Runner 直接调用即可。

同时，应将原阶段 2 计划中的 DocumentLineDeduplicator 从默认后训练主漏斗中移除。该算子在 v1.5.2 是为网页预训练清除导航栏、版权声明等跨文档样板行设计的，强行施加在 SFT 代码与数学推理语料上会破坏 import math、return None、Step 1: 或 JSON 花括号等合法高频结构行。可将其保留为可选的“网页原始语料预清洗”演示开关，并在项目 README 中专门论述“为何预训练行去重不能盲目搬用于 SFT 代码语料”，化冗余为深度技术亮点。此外，继续严守阶段 1 建立的纯文本 WSL ext4 独立环境底线（不引入 Ray、Spark 与音视频重依赖），并将自研算子规范沉淀在 custom_pipeline/ops/ 中（可选兼容 v1.5.5 的 load_op_plugins() 插件接口）。

## 二、纠偏：修正当前规划中的四处方法论偏差

| 偏差维度 | 当前项目二原规划隐患 | 依据行业实证的纠偏方案 |
| --- | --- | --- |
| 1. 清洗范式混用 | 将后训练数据平铺为单一 text 字符串，沿用预训练风格的长度/行去重/MinHash 过滤 | 改为后训练三态（SFT / DPO / RLVR）字段感知治理：SFT 校验多轮角色交替、空回复与 Python AST 语法；新增轻量 DPO 卫生过滤器（剔除 chosen == rejected、截断 len(chosen)/len(rejected) > 1.5 防长度偏置、过滤低 Score Margin 模糊对）与 RLVR 准入校验器（数学真值正则可抽取性 + 代码单测语法检查 + 可选 Pass-Rate 0.1–0.9 离线难度带筛选） |
| 2. 去污染对象与测试集失真 | benchmark_contamination_filter 作用于整条样本，且“插针”基准未包含同领域合法近邻题，难以真实衡量误杀率（FPR） | 严格落地 Tulu 3 的 Prompt-Only 匹配原则，仅在 Prompt 字段执行 8-gram 重叠与向量召回，并对代码题做通用模板词归一化；在“插针”盲测集中除植入原题与改写题外，必须追加 50–100 条同知识域、同题型但逻辑独立的“硬负例（Hard Negatives）”，以实测 Recall 与硬负例 FPR 正面回应 Tulu 3 对纯向量去污易误杀同主题样本的质疑 |
| 3. 只删垃圾、缺少价值精选 | 清洗管道止步于去重与去污染，缺乏从数万条干净语料中浓缩出高信息量、高多样性核心集的筛选算法 | 补齐 Superfiltering + DEITA Repr Filter 精选层：利用轻量代理模型（如本地 ONNX/GPT-2-125M 或复用项目一 WSL Worker）计算 IFD，硬性剔除所有 IFD > 1 的失配噪音并优选高难度样本，随后按得分降序执行嵌入余弦距离贪心多样性过滤（Repr Filter），将数万条语料浓缩为数千条高密度核心集 |
| 4. 消融对照存在混淆变量 | 仅对比“A 组全量脏数据 vs. B 组精选干净子集”，难以排除随机抽样运气、有效步数差异或对项目一 30 题过拟合的质疑 | 升级为三组等步数/等 Token 预算受控消融：A 组（未清洗含污染底池的等量随机子集）、B 组（仅基础过滤 + MinHash + 表层 n-gram 去污）、C 组（完整四级抗污染 + Superfiltering IFD + Repr Filter 多样性精选）；三组锁定相同 Qwen3.5-2B 基座、NF4 QLoRA 超参、种子与步数，送回项目一在冻结官方 GSM8K、Clean 静态集与动态扰动 Unseen 集上交叉验收，并报告 Bootstrap 95% CI |

## 三、补优：适配 RTX 4060 8GB + WSL 的升级架构与五项可量化验收凭证

完成上述去重与纠偏后，项目二应明确界定其输入数据与接入方式（聚焦标准 JSONL/Parquet 格式的纯文本 SFT/DPO/RLVR 后训练语料，上游通过固定 Hugging Face revision 的公开数据集如 MetaMathQA/CodeAlpaca/OpenHermes、外部强模型合成数据或脱敏业务日志接入，明确排除原始 HTML 网页与多模态素材），并以五层清晰解耦的工程架构落地：

1. L0 轻量化合规底座（已完成）：锁定 data-juicer v1.6.3、Apache-2.0 LICENSE 与自研 NOTICE，基于 WSL2 ext4 纯 CPU 虚拟环境运行白名单 YAML Runner 与 FusedSequentialBatchOp 算子融合。
2. L1 三态后训练基础治理层：直接调用上游 pii_redaction_mapper、document_deduplicator 与 document_minhash_deduplicator，叠加自研 sft_schema_ast_filter、dpo_pair_hygiene_filter 与 rlvr_verifiability_filter。
3. L2 Prompt-Only 分层抗污染漏斗：第一级封装 benchmark_contamination_filter 为 Prompt-Only 8-gram 重叠并增加 2% 库级告警；第二级以 fastembed（ONNX Runtime，无 Torch 依赖）在纯 CPU 上执行句向量 Top-K 召回，再对高危候选调用 DeepSeek API（带本地结果缓存）做二元语义改写等价复核。
4. L3 价值精选与内生审计层：落地基于极小代理模型的 Superfiltering IFD 过滤（剔除 IFD ≥ 1.0 噪音）、DEITA 式 Repr Filter 贪心多样性采样，以及基于 fastembed 嵌入核矩阵计算的 Vendi Score 与 Partition Entropy 谱多样性审计报告生成器（AUDIT_REPORT.md 与 audit.json）。
5. L4 物理隔离的下游消融闭环：将 A/B/C 三组等预算数据集导出为标准 JSONL 与清单，直接复用项目一已验证的 WSL GPU Worker（RTX 4060 8GB 峰值约 3.69 GiB）完成 NF4 QLoRA 训练，并交由项目一的冻结 GSM8K 与动态变体 Unseen 集输出回归对比报告。

为了彻底打消“无法有凭证地证明清洗后数据达到高质量”的疑虑，项目二最终在仓库 docs/experiments/ 中必须交付以下 5 项可程序化复现的硬核验收凭证：

1. 可控插针与硬负例混淆矩阵凭证：在 20k–50k 固定 revision 开源混合底池中，植入精确重复、近似改写重复、GSM8K/HumanEval 原题、DeepSeek 深度改写考题与同域合法硬负例，产出分级 Precision、Recall 与 FPR 对比表，定量展示语义复核如何补齐 v1.6.3 原生 n-gram 算子对改写泄露的漏检，同时把同域硬负例误杀率控制在低位。
2. 数据内生画像与谱多样性凭证：对比清洗精选前后的漏斗留存率与规则交集、IFD ≥ 1.0 噪音清除率、DPO 长度比（≤ 1.5）与 Margin 分布收敛度、代码 AST 合法率（100%），以及 Vendi Score 和 Partition Entropy 指标，有凭证地证明精选小核心集在大幅降噪的同时未发生主题或风格坍缩。
3. 工程吞吐与确定性复现凭证：实测开启与关闭 FusedSequentialBatchOp 的处理吞吐（docs/sec）、总耗时与峰值内存（Peak RAM），并对两次独立运行的输出文件与审计报告执行 SHA-256 100% 一致性校验。
4. 人工边界证据抽查凭证：在 AUDIT_REPORT.md 中固化 20 条脱敏边界样本（10 条被语义复核拦截的改写泄露题 + 10 条擦边放行的同域合法硬负例），逐条列明训练原文、命中基准题、相似度分值与复核理由，确保所有路径均转换为仓库相对路径且无密钥残留。
5. 三组等预算下游 QLoRA 消融凭证（联动项目一）：在锁定 Qwen3.5-2B、NF4 QLoRA 超参、随机种子与相同训练步数的条件下，记录 A（未清洗随机）、B（表层去污）、C（全链路治理 + IFD/多样性精选）三组在冻结 GSM8K 与动态扰动 Unseen 集上的得分、配对转移与 95% Bootstrap 置信区间——用实证数据检验 A 组是否存在因改写污染引发的原题虚高与动态掉分，检验 C 组能否以更精简的数据规模取得更稳健的泛化表现，并在报告中严守声明边界，不将单卡小规模实验过度夸大为统计显著的通用能力定论。

按此经过一线开源源码与顶会论文校准的蓝图推进阶段 2 至阶段 6，项目二将与项目一（lora-eval-bench）在技术栈、算法深度与求职叙事上形成严密的“上游三态语料治理与抗污染引擎 × 下游标准基准评测与回归飞轮”双闭环。
