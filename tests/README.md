[中文|[English](README_en.md)]

# BytePiece 测试套件

本目录只存放随源码分发的轻量测试脚本（含 sdist），不包含大体积语料或模型；全部脚本在独立子进程中运行，不依赖系统 `/tmp`。

## 1. 一键运行

先安装当前源码包及可选测试依赖，然后在**仓库根目录**执行：

```bash
pip install . any-gram sentencepiece protobuf tokenizers transformers jinja2
python tests/run_all.py                  # 运行全部 12 套测试
python tests/run_all.py test_full_api.py # 运行指定测试
```

## 2. 测试清单

| 脚本 | 覆盖内容 |
| :--- | :--- |
| `test_docs.py` | 全仓 Markdown 文档静态检查（行内 `$`...`$`、块级 `$$` 前后空行与多行禁缩进、LaTeX 括号/环境/上下标配对、中英文档公式一致性，含正反例自检） |
| `run_guide_examples.py` | 自动提取并执行 `docs/guide.md`（17 个）与 `docs/guide_en.md`（17 个）中全部 34 个 Python 示例块 |
| `test_high_order.py` | **高阶训练与压缩率约束（`Trainer(order=..., min_compression=...)`）8 组专项测试**（`order` 参数校验、`order=1` 逐位一致、有限阶/`'inf'` 训练、跨线程确定性、多档导出、文档排序不变性、流式与多字节 UTF-8 $`k \ge 3`$ 拆分、固定 `min_compression` 自动定词表与双约束） |
| `test_all_params.py` | **69 组全参数矩阵**（所有公开类/方法的每一个参数、`drop_dead` 开关、RAM/`pread`/流式三路一致、边界值与非法输入校验） |
| `test_full_api.py` | **35 组 API 测试**（Trainer 直接产出 Tokenizer、Tokenizer 加载/保存/序列化、NumPy 零拷贝解码与 C++ 字符偏移快速通道、批量/Offset/截断/Padding/张量、生态导出） |
| `test_innovations.py` | 特殊符号 ID 冲突保护与原子回滚、可定位批量报错、`atomic × special` 正交属性、训练期 ID 预留、`{% generation %}` 掩码、模板编译缓存的隔离/沙箱/pickle/并发测试、6 态 UTF-8 合法前缀合并门控与原始字节无损往返 |
| `test_roadmap.py` | 二进制 `mmap` 毫秒级加载、`pickle`、HF 无损导出逐文档比对、模板/FIM/Chat、字符/字节 Offset、流式解码 |
| `test_audit_round2.py` | 生成器临时输入的批量生命周期（ASCII / Unicode / bytes、Flat、采样、多线程）、批量错误状态跨调用重置、特殊符号移除清理、空/混合词片与 list 输入拒绝、**Grow-and-Prune 最小熵训练（含 6 态 UTF-8 门控、整段精确解码、单/多档逐位一致及 1 阶删除熵损剪枝）与纯 Python 数学参考实现逐位对照**、RAM / `pread` 溢盘 / 流式三路逐位一致 |
| `test_special_fix.py` | 特殊符号白/黑名单与 `split_special_tokens` 匹配控制 |
| `test_sampling.py` | **完美采样统计检验**（穷举全切分对比 TVD / KL 散度）、跨线程种子确定性、极端 `alpha`（`1e308`/`NaN`/`inf`）防御、残缺/非 UTF-8/重名词表的 SP 导出回归 |
| `stress_fuzz.py` | **13,000 轮模糊压测**（随机字节/采样/HF 对齐、特殊符号注入、截断填充、损坏二进制头、`isolate_digits × ensure_unicode` 训练确定性） |
| `test_regression.py` | **回归锚点**（1,500 条开源三域样本 `.bpk` SHA256 与 `spawn` 多进程 pickle；旧版 80k JSON 模型在开源样本上的推理 SHA256；开源 5,000 篇切片训练：`isolate_digits` × `ensure_unicode` 共 4 组的纯 C++ 词频与 `.bpk` SHA256，以及 `Trainer` 封装逐字节一致性）；全部哈希跨 Python / NumPy 版本逐位一致 |

> 测试会自动探测仓库同级的 `../tmp/` 工作区（可用环境变量 `BYTEPIECE_WORK` 指定其他路径）并复用其中的缓存模型与语料；对外发布环境下若无缓存，会自动退化为内置语料迷你训练或跳过外部语料检查，不会报错。

## 3. Sanitizer 压测（Linux + GCC）

在任意目录执行（需要已通过 `pip install .` 安装当前包及上述测试依赖）：

```bash
bash tests/sanitizers/run_sanitizers.sh
```

脚本会在临时目录构建带 `-fsanitize=address,undefined` 的扩展模块跑模糊压测与参数矩阵，随后运行纯 C++ LeakSanitizer（`leak_pure_cpp.cpp`，0 泄漏基准）和 16 线程 ThreadSanitizer（`tsan_mt.cpp`；有 `../tmp/models/stats_240k.bpk` 时用大词表压测，否则自动使用内置词表）。

## 4. 性能基准与外部大文件工作区

- 开源可复现训练/分词对比：见 [`docs/benchmarks.md`](../docs/benchmarks.md)（`python docs/run_benchmark.py`）。
- 高阶 BPB-$`n`$ 谱系、词表不动点审计与切分边界稳定性诊断（需 `any-gram>=0.1.3` 与外部 JSONL 语料，不纳入 `run_all.py`）：`python tests/eval_high_order.py --model model.bpk --train train.jsonl --eval-dir eval/ --audit --stability-docs 200`。
- 如需在仓库外部目录缓存大体积测试语料或预训练模型，可通过环境变量 `BYTEPIECE_WORK` 指定工作区路径（默认自动探测仓库同级 `../tmp/`；不存在时自动跳过外部语料检查，不影响测试套件运行）。
