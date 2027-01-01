[首页](../README.md) · [指南](../docs/guide.md) · [原理](../docs/algorithm.md) · [实现](../docs/implementation.md) · [基准](../docs/benchmarks.md) · [模型](../models/README.md) · [日志](../docs/CHANGELOG.md) · **测试** &nbsp;|&nbsp; [English](README_en.md)

# BytePiece 测试套件

切分能还原输入，怎样确认它还是得分最高的路径？固定种子能复现采样，怎样确认每条路径出现的频率也对？BytePiece 分别用完整的动态规划表和穷举得到的路径分布作参照。训练测试则从词频复算合并与拆分的代价，再核对导出的词表。

[运行与覆盖条件](#1-一键运行) · [按问题找测试](#2-测试清单) · [手算剪枝代价](#c-数学对照) · [原生压测](#3-sanitizer-压测linux--gcc) · [留出集评测](#4-性能基准与外部大文件工作区)

## 1. 一键运行

在含 `setup.py` 的仓库根目录执行。源码安装需要 Python 3.8+ 和 C++17 编译器。下面先安装当前源码包和全套测试依赖，再分别演示运行全部 12 个脚本和只运行一个脚本：

```bash
pip install ".[high-order]" sentencepiece protobuf "tokenizers<1" transformers jinja2
python tests/run_all.py
python tests/run_all.py test_full_api.py
```

[`run_all.py`](run_all.py) 用当前 Python 解释器依次启动独立子进程。它们共用一个临时工作目录，导入已安装的 BytePiece。可传入多个脚本名，例如 `python tests/run_all.py test_docs.py run_guide_examples.py`。只做静态文档检查时，直接运行 `python -B tests/test_docs.py`，只需 Python 标准库。

全部脚本以状态码 0 退出时，入口报告 `ALL 12 TEST SUITES PASSED!`。有失败时，入口跑完其余脚本，列出 `FAILED SUITES` 并以状态码 1 退出。要确认实际覆盖范围，还要看各脚本中的 `SKIP` 和 `[skip]`。

### 哪些条件影响覆盖？

- **高阶训练。** `.[high-order]` 安装 `any-gram>=0.2.0`，优先使用预编译扩展。找不到 `any_gram` 时，`test_high_order.py` 仍检查参数、一阶训练、审计候选和稳定性取样，随后跳过高阶实训。指南示例直接调用高阶训练，需要安装该依赖。[构建工作流](https://github.com/bojone/bytepiece/actions/workflows/build_wheels.yml)在隔离环境中安装 Jinja2 和 any-gram 0.2.0，运行高阶训练并向生长探针与剪枝回调注入故障，检查 `RuntimeError` 的传播。
- **平台与版本。** 拉取请求在 Linux 上从源码包安装并测试。推送到 `main` 时，在 Linux、Windows 和 macOS 上用 CPython 3.12 检查 wheel。手动运行或推送 `vX.Y.Z` 标签时，从同一份源码包为 CPython 3.9–3.14 构建并测试 42 个 wheel：Linux x86-64 和 ARM64 各含 manylinux 与 musllinux，另有 Windows x64、macOS Intel 和 Apple Silicon。两种 Linux 架构还用 Python 3.8 测试源码安装。推送与包版本相符的标签且全部检查通过后，工作流将 wheel 和源码包发布到 PyPI。
- **模板与导出。** 字符串对话模板使用 `jinja2`；Hugging Face 导出使用 `tokenizers`，适配器另需 `transformers`；SentencePiece 导出使用 `sentencepiece` 和 `protobuf`。指南示例和调用这些接口的测试都需要相应依赖，缺包会使脚本失败。
- **外部文件。** [`_common.py`](_common.py) 默认在仓库的同级目录 `../tmp` 查找缓存。可在运行前把 `BYTEPIECE_WORK` 设为工作区的**绝对路径**，以便子进程切换目录后仍能找到文件。下表路径均相对于该工作区。

| 缓存 | 有缓存时 | 缺少时 |
| :--- | :--- | :--- |
| `models/bytepiece.eu.plus.80k.json`，其次为同名 `.model` | `test_full_api.py` 和 `test_roadmap.py` 加载旧版 80k 词表；满足下一行的回归条件时另核对旧模型的编码摘要 | 前两个脚本生成小型 JSON 词表；跳过旧模型摘要 |
| `models/open_50k_anchor.bpk` **和** `data/open_bench_data/t32_e8/` | `test_regression.py` 核对公开语料的编码、跨进程序列化和训练摘要 | 缺任一项就打印 `[skip]`，改用内置样本训练并核对 NFC 文本往返 |
| `data/open_bench_data/t32_e8/` | `test_roadmap.py` 取 `eval_zh.jsonl` 的前 200 篇，逐篇核对 Hugging Face 导出的 ID | 改用内置样本 `SAMPLE_DOCS` |
| `models/stats_240k.bpk` | [第 3 节](#3-sanitizer-压测linux--gcc)的线程压测加载大词表 | 改用内置词表 |

语料分支按**目录是否存在**选择。目录一旦存在，脚本就会打开所需文件。完整回归需要 `eval_zh.jsonl`、`eval_en.jsonl`、`eval_code.jsonl` 和 `train_mix.jsonl`，每行是带 `text` 字段的 JSON 对象。文件缺失会报错，内容或次序变化会影响摘要。

## 2. 测试清单

### 文档与示例

| 脚本 | 如何核对 |
| :--- | :--- |
| [`test_docs.py`](test_docs.py) | 用正反例自测检查器，再检查公式标记、链接和锚点。中英文的独立公式、表格尺寸、标题数和基准表格数字须对应。从 CSV 复算 B/Tok 和 BPB，核对 900 MB 的混合与分域评测表、两轮拆分评分耗时及剪枝对比图。两份 CSV 中的同一模型须具有相同摘要和训练配置。对照源码检查版本号、回调名和两份实现篇的章节顺序。 |
| [`run_guide_examples.py`](run_guide_examples.py) | 按顺序提取两份指南中的所有 Python 代码块，每块在新的全局命名空间中执行。遇到异常时报告文件、块号和起始行。 |

### 训练与分词

| 脚本 | 如何核对 |
| :--- | :--- |
| [`test_audit_round2.py`](test_audit_round2.py) | Python 参照按不重叠的相邻词对复算合并收益，用 6 态 UTF-8 规则筛选，逐轮调用 `Tokenizer` 重切整篇。对给定词频表，另用 Python 动态规划禁用待删词片，复算一阶删除代价并比较词频。小语料上逐字节比较训练结果、多档与单档输出。另查生成器临时输入在普通批量、扁平批量、采样和多线程下的生命周期，跨调用错误重置、移除注册符号、空词表、混合键词表和非法列表输入。 |
| [`test_high_order.py`](test_high_order.py) | 默认训练与 `order=1, cache=False` 的模型字节须相同。检查文档级留一能剪掉仅在一篇中反复出现的指定词片。高阶实训记录两轮剪枝回调，核对训练器复用、多档导出、流式输入与异常传播、B/Tok 下限和双预算冲突。另用小词表及带重复项的 JSONL 检查[第 4 节](#4-性能基准与外部大文件工作区)的候选选择和取样顺序。 |
| [`test_sampling.py`](test_sampling.py) | 穷举切分核对采样分布。在 65,536 和 65,537 字节的输入上比较两种回溯指针布局，核对平局、偏移及采样结果。在下方的采样例中，`alpha=1e6`、`1e308` 须返回最优路径；`NaN` 和正负无穷均须被拒绝。另测 SentencePiece 导出时的残缺词表、非 UTF-8 字节、空格和重名冲突。 |

**怎样确认采样分布？** `test_perfect_sampling_distribution` 根据 `TOY_COUNTS` 中的 9 个词频，穷举 `abcabcabca` 的 251 条切分路径。对路径 $`s`$，将沿途词片的对数概率相加得到 $`S(s)`$，再将 $`\exp(\alpha S(s))`$ 在所有路径上归一化，得到 $`p_s`$。例如 $`\alpha=0`$ 时，每条路径的概率都是 $`1/251`$。

对 `alpha` 为 0、0.2、1 的三组实验，各采样 40,000 次。记 $`\hat p_s`$ 为路径 $`s`$ 的经验频率。每组须同时满足总变差距离和 KL 散度的判据：

$$
\frac{1}{2}\sum_s\lvert\hat p_s-p_s\rvert\lt0.045,\qquad
\sum_{s:\hat p_s\gt0}\hat p_s\ln\frac{\hat p_s}{p_s}\lt0.005.
$$

另将种子重设为 42，比较 1 线程、16 线程和 16 线程扁平批量的 ID 序列，要求逐项相等。分布检验和复现检验分别对应[完美采样](../docs/algorithm.md#4-完美采样)的路径概率与实现的随机数分配。

**怎样确认高阶剪枝用了指定的模型？** `check_anygram_dependency` 核对缺包、缺版本、版本过低或缺少任一回调时的异常。C++ 测试用 `static_assert` 核对两个 v1 函数指针的类型。

`check_pruning_cache` 记录六阶生长探测和 `order=2`、`order=6`、`order='inf'` 的剪枝调用，核对文档数、线程数、阶数和成功时的空指针返回值。该样本的三种阶数均触发两轮剪枝，两轮均须有候选且 `cache=int(trainer.cache)`。无穷阶在 C ABI 中记作 `0`。

- 默认值与显式 `cache=True` 的模型逐字节相等。复用同一训练器并切换到 `False` 时，首轮候选数相同，本例的模型字节不同。
- `ag_bp_probe_v1`（7 个参数）输出基座留一总比特数。`ag_bp_splits_v1`（12 个参数）输出留一代价增量（拆分后减拆分前）。`check_scoring_errors` 分别注入错误串、非有限值和负的探针总分，检查 `RuntimeError` 中的阶段名，以及回调报错时的原始信息。
- 固定文档顺序，1 线程和 4 线程的无穷阶模型须逐字节相等。打乱文档后，一阶模型仍须逐字节相等；无穷阶用例要求两份词表的大小相差至多 10。

### 公开接口与集成

| 脚本 | 如何核对 |
| :--- | :--- |
| [`test_all_params.py`](test_all_params.py) | 复用训练器并改变参数，核对类型、边界值、非法输入、ASCII 数字分块和 `drop_dead`。比较内存、临时文件（`pread`）和流式读取三种配置。`test_audit_round2.py` 另用超过 1 MiB 的语料核对 `cache_mb` 为 64、1、0 时的输出。 |
| [`test_full_api.py`](test_full_api.py) | 35 组检查覆盖 `Trainer` 返回的 `Tokenizer`、保存与重载、缓冲区生命周期、NumPy 零拷贝解码、C++ 字符偏移快速路径、批量、截断、填充、张量和导出。对跨行长文本，用完整的 Python Viterbi 表逐词片核对环形缓冲区的结果，再按字节偏移拼回输入；另测 900 字节的词片。 |
| [`test_innovations.py`](test_innovations.py) | 核对 ID 冲突时的整批回滚、报错位置、训练期 ID 预留和 `atomic` 与 `special` 的独立作用。比较字符和字节偏移下的 `{% generation %}` 回答掩码，覆盖空回答、组合字符和显式偏移输出。另查模板缓存隔离、动态参数、沙箱和 `pickle`，以及 UTF-8 合并限制和原始字节往返。 |
| [`test_roadmap.py`](test_roadmap.py) | 记录 `mmap` 加载耗时（毫秒），比较加载前后、`pickle` 往返和 Hugging Face 导出的 ID。另查双句、中间填充（FIM）和对话模板、字符与字节偏移、截断填充，以及跨词片的 UTF-8 流式解码。 |
| [`test_special_fix.py`](test_special_fix.py) | 分别核对 `allowed_special`、`disallowed_special` 和 `split_special_tokens`。例如，启用拆分后，命中显式禁止的符号仍须抛出 `ValueError`。 |

### 压测与回归

| 脚本 | 如何核对 |
| :--- | :--- |
| [`stress_fuzz.py`](stress_fuzz.py) | 13,000 轮随机测试：字节、词表、采样和 Hugging Face 对照 3,000 轮；特殊符号、NFC、偏移和流式解码 3,000 轮；截断、填充和掩码 2,000 轮；截断或改写二进制文件 5,000 轮。另在 `isolate_digits` 与 `ensure_unicode` 的 8 种组合下比较 1 线程和 16 线程的模型字节。 |
| [`test_regression.py`](test_regression.py) | 按[第 1 节](#哪些条件影响覆盖)的条件启用固定 SHA-256 参照。中文、英文和代码各取前 500 篇，共 1,500 篇；另用 `spawn` 和 `pickle` 比较前 100 篇的跨进程编码。旧版 80k 模型在同一批语料前加 8 条边界样本。训练取前 5,000 篇，词表上限为 5,000，交叉 `isolate_digits` 的 0、1 和 `ensure_unicode` 的两个取值。 |

**怎样复核摘要？** 编码摘要按文档顺序写入十进制 ID，篇内用逗号分隔，每篇以分号结尾。训练摘要分别对按词片字节排序的 `词片:频数;` 序列和整个 `.bpk` 文件计算。脚本用同一组常量检查不同 Python 和 NumPy 版本的结果，并逐字节比较 32 线程 `_core.train()` 产出的词频表经 `Tokenizer` 序列化后的模型与 4 线程 `Trainer` 的输出。

### C++ 数学对照

[`test_core.cpp`](test_core.cpp) 直接调用训练内核，单独编译运行。以 `check_unigram_loss` 为例，`a`、`b`、`aba`、`c` 的频次是 12、7、4、9。将 4 个 `aba` 都拆为 `a + b + a`，每次增加 2 个 token，`a` 共增加 8 次，`b` 增加 4 次。按[一阶代价](../docs/algorithm.md#3-grow-and-prune)直接复算无平滑、无留一修正的增量：

$$
L(\boldsymbol c)=T\ln T-\sum_i c_i\ln c_i,\qquad T=\sum_i c_i,
$$

$$
\Delta=L(20,11,9)-L(12,7,4,9)\approx-0.654436\ \mathrm{nat}.
$$

测试用未舍入的值比较，要求绝对差小于 $`10^{-12}`$ nat。另在词片 ID 重新编号后，核对冻结的留一修正仍对应原词片。其他判据如下：

| 验证对象 | 独立参照 |
| :--- | :--- |
| 路径与偏移 | 让每字节得分都为 −1。`aba` 平局时优先取最长末词片，正序为 `a + ba`，从偏移 7 开始得到 `[7, 8)` 和 `[8, 10)`。另查反向回溯、禁用整词片后的替代切分和高阶候选批次的 ID 与偏移。 |
| 文档级留一 | 逐篇扣除该篇的词频和篇长，取平滑常量 $`10^{-4}`$，与直方图归并结果比较。覆盖单次和重复出现、未见 ID 及 20 位打包边界两侧；逐词片分子对数项与总损失的绝对差须分别小于 $`1.1\times10^{-6}`$ 和 $`4\times10^{-6}`$ nat。 |
| 删除集合 | 对 5 个候选穷举 32 个子集。在给定额外 token 单价和最少删除数时，核对线性目标的最小值。另测嵌套拆分：若 `ab` 也删除，`abc` 须从 `ab + c` 改拆为 `a + b + c`。 |
| 预算与多档输出 | 核对两轮预算分配、约束冲突、乱序与重复目标、按 B/Tok 探测生长停止点，以及未完成的 UTF-8 前缀拆回字节后的计数。压缩率下限为 1 时，仍可探测停止点，剪枝时无需限制 token 数。 |
| 并行异常 | 分别在调用线程和工作线程抛出异常，核对其余线程均已结束，且调用方收到原异常。 |

在仓库根目录用 Python 开发头文件和 C++17 编译器运行：

```bash
mkdir -p build
g++ -O2 -std=c++17 -pthread $(python3-config --includes) tests/test_core.cpp \
    -o build/test_core $(python3-config --embed --ldflags) \
    -Wl,-rpath,"$(python3 -c 'import sysconfig; print(sysconfig.get_config_var("LIBDIR"))')"
./build/test_core
```

## 3. Sanitizer 压测（Linux + GCC）

安装第 1 节的测试依赖、Python 开发文件及相应的 GCC 运行库后，在仓库根目录执行。脚本默认使用 `python3`，可用环境变量 `PYTHON` 指定已安装 BytePiece 的解释器。

```bash
bash tests/sanitizers/run_sanitizers.sh
```

[脚本](sanitizers/run_sanitizers.sh)在临时目录依次执行三组检查：

1. **越界访问与未定义行为。** 用 `-fsanitize=address,undefined` 重建扩展，依次运行模糊压测、训练审计、参数矩阵、完整 API、采样和高阶训练 6 个脚本。
2. **内存泄漏。** 用 LeakSanitizer 单独运行纯 C++ 的 [`leak_pure_cpp.cpp`](sanitizers/leak_pure_cpp.cpp)，基准为 0 泄漏。
3. **线程访问。** 用 ThreadSanitizer 运行 [`tsan_mt.cpp`](sanitizers/tsan_mt.cpp)。16 个线程共享同一分词器，每线程编码 2,000 次，交叉使用 Viterbi、采样和偏移选项。

## 4. 性能基准与外部大文件工作区

[`run_benchmark.py`](../benchmarks/run_benchmark.py) 比较公开语料上的训练与分词性能，复现命令见[性能基准](../docs/benchmarks.md)。若要评估一份已训练的词表，用 [`eval_high_order.py`](../benchmarks/eval_high_order.py) 和 `any-gram>=0.2.0`。事先分开训练集和留出集；`--eval-dir` 接受单个 JSONL 文件或含 `eval_*.jsonl` 的目录。每行可为字符串或带 `text` 字段的对象。

```bash
python benchmarks/eval_high_order.py --model model.bpk \
    --train train.jsonl --eval-dir eval/ --dedup-eval --audit --stability-docs 200
```

**哪些文档参与评测？** 脚本跳过空文本，先做 NFC 归一化。启用 `--dedup-eval` 时，按文件名排序后在整个留出集内只保留每篇文本首次出现的位置。留出集打分与稳定性取样共用这一顺序。训练集单独读取。

| 问题 | 计算方法与读数 |
| :--- | :--- |
| 留出集有多容易预测？ | 每份词表只拟合一次 any-gram。默认阶数为 `1,3,6,inf`。用 `loo=-1` 比较基座（`bpb`）和开启文档前缀缓存（`bpb_cache`）的结果。设总预测代价为 $`L`$ 比特，NFC 文本共 $`B`$ 个 UTF-8 字节、$`T`$ 个 token。先跨域求和，再算 BPB $`=L/B`$ 和 B/Tok $`=B/T`$（`btok`）。 |
| 拆掉哪个词片可能节省比特？ | `--audit` 从本次训练词流中实际出现的多字节普通词片出发，禁用自身，用词表中其余普通词片求总分最高的切分。跳过注册符号、空 ID 槽和无替代路径的词片，支持只有分数的词表。两种模式分别用 `delta_bits(splits, order='inf', cache=...)` 估计留一损失增量。`negative_frac` 是增量为负的候选占比，各规则都相对原词流单独评估。 |
| 采样会移动多少边界？ | `--stability-docs N` 每个文件先取保留的前 N 篇，再筛选长度严格大于 50 个字符的文档，短篇占用名额。以 Viterbi 的内部边界集合 $`R`$ 为参照，跳过 $`R`$ 为空的文档。每篇采样 3 次（默认 `alpha=0.3`），对每次的边界集合 $`S`$ 计算 $`2\lvert R\cap S\rvert/(\lvert R\rvert+\lvert S\rvert)`$，按域取平均，得到 `boundary_f1`。 |

**用小样本复核筛选顺序。** `test_audit_observed_splits` 中，训练词流出现了 `abc`，却没有单独出现 `ab`。审计只提出 `abc → ab + c`：候选须在训练词流中出现，替代词片只须在词表中。`test_stability_sample` 则先把 `é` 放入去重集合，再读入两种写法的 `é`、两篇 `b`、`c`、`d`，取前 2 篇得到 `b` 和 `c`。这是长度筛选前的结果。

解读 `boundary_f1` 时还要看有效样本。若前 N 篇中没有长度超过 50 的文本，该域没有 F1 条目。若有长文本但所有参照切分都没有内部边界，函数返回默认值 `1.0`。
