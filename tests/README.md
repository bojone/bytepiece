[首页](../README.md) · [指南](../docs/guide.md) · [原理](../docs/algorithm.md) · [实现](../docs/implementation.md) · [基准](../docs/benchmarks.md) · [模型](../models/README.md) · [日志](../docs/CHANGELOG.md) · **测试** &nbsp;|&nbsp; [English](README_en.md)

# BytePiece 测试套件

从仓库根目录调用测试入口。每个脚本都在独立子进程和临时工作目录中执行，使用已安装的 BytePiece。

## 1. 一键运行

先安装当前源码包及可选测试依赖，然后在**仓库根目录**执行：

```bash
pip install ".[high-order]" sentencepiece protobuf tokenizers transformers jinja2
python tests/run_all.py                  # 运行全部 12 套测试
python tests/run_all.py test_full_api.py # 运行指定测试
```

只检查文档时，运行 `python tests/run_all.py test_docs.py run_guide_examples.py`。

## 2. 测试清单

### 文档与示例

| 脚本 | 覆盖内容 |
| :--- | :--- |
| [`test_docs.py`](test_docs.py) | 检查公式、锚点、表格和中英文档一致性，核对 `_core.cpp` 的目录、章节、入口及两份阅读指南。 |
| [`run_guide_examples.py`](run_guide_examples.py) | 独立运行中英文指南中的全部 Python 示例。 |

### 训练与分词

| 脚本 | 覆盖内容 |
| :--- | :--- |
| [`test_high_order.py`](test_high_order.py) | 检查高阶剪枝的缓存开关、原生调用、压缩率约束、多档训练与线程确定性。 |
| [`test_audit_round2.py`](test_audit_round2.py) | 将 Grow-and-Prune 与 Python 参考实现对照，检查边界与批处理。 |
| [`test_sampling.py`](test_sampling.py) | 核对完美采样分布、随机种子与极端参数。 |

### 公开接口与集成

| 脚本 | 覆盖内容 |
| :--- | :--- |
| [`test_all_params.py`](test_all_params.py) | 检查参数矩阵、输入校验和不同存储路径。 |
| [`test_full_api.py`](test_full_api.py) | 测试训练、加载、编解码、偏移与第三方导出。 |
| [`test_innovations.py`](test_innovations.py) | 验证注册符号、模板掩码、UTF-8 合并和原始字节往返。 |
| [`test_roadmap.py`](test_roadmap.py) | 检查 mmap、pickle、模板、流式解码与 HF 导出。 |
| [`test_special_fix.py`](test_special_fix.py) | 测试特殊符号匹配、允许与禁止列表。 |

### 压测与回归

| 脚本 | 覆盖内容 |
| :--- | :--- |
| [`stress_fuzz.py`](stress_fuzz.py) | 随机覆盖字节、采样、截断、填充与损坏文件。 |
| [`test_regression.py`](test_regression.py) | 核对模型和分词结果的 SHA256，检查跨进程序列化。 |

<details>
<summary>详细覆盖范围</summary>

| 脚本 | 覆盖内容 |
| :--- | :--- |
| `test_high_order.py` | 一阶训练的二进制一致性；在二阶、六阶和无穷阶实训中记录两轮 `ag_score_delete_words_ex` 的阶数、留一设置、缓存开关与返回码；对比默认值和显式 `cache=True`，检查复用训练器切换到 `False` 的结果。另测多档、流式、跨线程、压缩率和双约束。 |
| `test_all_params.py` | **全参数矩阵**（训练器复用、参数类型校验、ASCII 数字分块、`drop_dead` 开关、RAM/`pread`/流式三路一致、边界值与非法输入校验） |
| `test_full_api.py` | **35 组 API 测试**（Trainer 直接产出 Tokenizer、Tokenizer 加载/保存/序列化、NumPy 零拷贝解码与 C++ 字符偏移快速通道、批量/Offset/截断/Padding/张量、生态导出） |
| `test_innovations.py` | 特殊符号 ID 冲突保护与原子回滚、可定位批量报错、`atomic × special` 正交属性、训练期 ID 预留、`{% generation %}` 掩码、模板编译缓存的隔离/沙箱/pickle/并发测试、6 态 UTF-8 合法前缀合并门控与原始字节无损往返 |
| `test_roadmap.py` | 二进制 `mmap` 毫秒级加载、`pickle`、HF 无损导出逐文档比对、模板/FIM/Chat、字符/字节 Offset、流式解码 |
| `test_audit_round2.py` | 生成器临时输入的批量生命周期（ASCII / Unicode / bytes、Flat、采样、多线程）、批量错误状态跨调用重置、特殊符号移除清理、空/混合词片与 list 输入拒绝、**Grow-and-Prune 最小熵训练（含 6 态 UTF-8 门控、整段精确解码、单/多档逐位一致及 1 阶删除熵损剪枝）与纯 Python 数学参考实现逐位对照**、RAM / `pread` 溢盘 / 流式三路逐位一致 |
| `test_special_fix.py` | 特殊符号白/黑名单与 `split_special_tokens` 匹配控制 |
| `test_sampling.py` | **完美采样统计检验**（穷举全切分对比 TVD / KL 散度）、跨线程种子确定性、极端 `alpha`（`1e308`/`NaN`/`inf`）防御、残缺/非 UTF-8/重名词表的 SP 导出回归 |
| `stress_fuzz.py` | **13,000 轮模糊压测**（随机字节/采样/HF 对齐、特殊符号注入、截断填充、损坏二进制头、`isolate_digits × ensure_unicode` 训练确定性） |
| `test_regression.py` | **回归锚点**（1,500 条开源三域样本 `.bpk` SHA256 与 `spawn` 多进程 pickle；旧版 80k JSON 模型在开源样本上的推理 SHA256；开源 5,000 篇切片训练：`isolate_digits` × `ensure_unicode` 共 4 组的纯 C++ 词频与 `.bpk` SHA256，以及 `Trainer` 封装逐字节一致性）；全部哈希跨 Python / NumPy 版本逐位一致 |

</details>

### C++ 数学对照

[`test_core.cpp`](test_core.cpp) 用等分路径检验平局规则、回溯方向、偏移及替代切分。随后逐篇扣除计数，核对一阶留一的逐词贡献和总损失，覆盖单次出现、重复频次及 20 位打包边界。剪枝测试把 `aba` 拆为 `a + b + a`，直接重算损失以核对重复子词的贡献。随后穷举小词表的所有删除子集，核对固定惩罚系数下的最优代价，并验证嵌套拆分与预算冲突。多档测试覆盖乱序和重复目标、压缩率停止条件及 UTF-8 前缀的字节计数回填。用 Python 开发头文件和 C++17 编译器在仓库根目录单独运行：

```bash
mkdir -p build
g++ -O2 -std=c++17 -pthread $(python3-config --includes) tests/test_core.cpp \
    -o build/test_core $(python3-config --embed --ldflags) \
    -Wl,-rpath,"$(python3 -c 'import sysconfig; print(sysconfig.get_config_var("LIBDIR"))')"
./build/test_core
```

## 3. Sanitizer 压测（Linux + GCC）

安装测试依赖后，在仓库根目录执行：

```bash
bash tests/sanitizers/run_sanitizers.sh
```

脚本会在临时目录构建带 `-fsanitize=address,undefined` 的扩展模块跑模糊压测与参数矩阵，随后运行纯 C++ LeakSanitizer（`leak_pure_cpp.cpp`，0 泄漏基准）和 16 线程 ThreadSanitizer（`tsan_mt.cpp`；有 `../tmp/models/stats_240k.bpk` 时用大词表压测，否则自动使用内置词表）。

## 4. 性能基准与外部大文件工作区

- [`run_benchmark.py`](../benchmarks/run_benchmark.py) 比较公开语料上的训练与分词性能，复现命令见[性能基准](../docs/benchmarks.md)。
- [`eval_high_order.py`](../benchmarks/eval_high_order.py) 对一份词表拟合一次 `any-gram>=0.2.0`，同时报告基座（`bpb`）和开启缓存（`bpb_cache`）的留出 BPB。`--audit` 对本次训练词流中实际出现的多字节普通词片，用词表中其余普通词片求最佳拆分，再用 `delta_bits()` 分别估计两种模式的增量。审计跳过注册符号和空 ID 槽，也支持只含分数的词表。`--dedup-eval` 先按 NFC 文本跨文件去重，再统计留出 BPB 和抽取边界 F1 样本。`--stability-docs N` 从每域前 N 篇中选取长度超过 50 个字符的文档计算 F1。训练集和留出集须事先分开。

```bash
python benchmarks/eval_high_order.py --model model.bpk \
    --train train.jsonl --eval-dir eval/ --dedup-eval --audit --stability-docs 200
```

用 `BYTEPIECE_WORK` 指定外部工作区。没有本地缓存时，相关测试会改用内置样本，或跳过依赖外部语料的检查。
