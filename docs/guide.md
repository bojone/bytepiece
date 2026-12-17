[首页](../README.md) · **使用指南** · [算法原理](algorithm.md) · [代码实现](implementation.md) · [性能基准](benchmarks.md) · [更新日志](CHANGELOG.md) &nbsp;|&nbsp; **中文** / [English](guide_en.md)

# BytePiece 使用指南

本文档面向日常使用，按任务场景介绍 BytePiece 的训练、分词、特殊符号、下游训练管线与生态导出。
数学原理见 [algorithm.md](algorithm.md)，源码解析见 [implementation.md](implementation.md)，性能对比见 [benchmarks.md](benchmarks.md)。

## 目录

1. [安装与快速上手](#一安装与快速上手)
2. [训练指南](#二训练指南trainer)
3. [分词与批处理](#三分词与批处理tokenizer)
4. [特殊符号完全指南](#四特殊符号完全指南)
5. [下游训练管线](#五下游训练管线)
6. [模型保存与生态对接](#六模型保存与生态对接)
7. [公开 API 速查](#七公开-api-速查)

---

## 一、安装与快速上手

通过 pip 安装（Python 3.8+，运行时仅依赖 `numpy`；从源码安装仅需 C++17 编译器）：

```bash
pip install -U bytepiece
```

可选依赖：高阶训练（`order >= 2` 或 `'inf'`）需 `any-gram>=0.1.3`；Jinja2 对话模板需 `jinja2`（也可直接传入 Python 函数模板）；导出 HuggingFace `tokenizer.json` 需 `tokenizers`；转为 `PreTrainedTokenizerFast` 需 `transformers`；导出 SentencePiece 模型需 `sentencepiece` 与 `protobuf`（`pip install sentencepiece protobuf`，SP 官方包未自动声明 `protobuf` 依赖）。

最小训练与分词闭环：

```python
from bytepiece import Trainer

corpus = [
    '今天天气还行',
    '今天的天气真好！',
    '这是一家不错的餐厅',
    '这个主意不错，大家都觉得可行。',
]
tokenizer = Trainer(max_vocab_size=1000).train(corpus, workers=4, verbose=False)
ids = tokenizer.encode('今天天气不错')
print(ids)
print(tokenizer.decode(ids))
print(tokenizer.ids_to_pieces(ids))
```

输出（即便只有 4 句话，也能切出 `['今天', '天气', '不错']` 三个完整的词）：

```text
[264, 265, 263]
今天天气不错
[b'\xe4\xbb\x8a\xe5\xa4\xa9', b'\xe5\xa4\xa9\xe6\xb0\x94', b'\xe4\xb8\x8d\xe9\x94\x99']
```

> **注意**：训练词表的质量取决于语料的**多样性与规模**，切勿用 `* 50` 等方式把少量相同句子重复多遍来“凑数据”——重复不会带来新上下文，反而会让模型把整句粘成超长碎片，切不出通用词。实际训练请使用足量的真实语料（如几 MB 以上文本）。

> **从 `0.9.x` 升级到 `1.0.0`**：
> - **模型文件完全兼容**：`1.0.0` 可直接加载 `0.6.3`～`0.9.4` 的全部 `.model` / `.json` / `.bpk` 模型；`1.0.0` 保存的 `.bpk` / `.json` 亦可在 `0.9.4` 上加载并逐 token 一致，推理 API 无破坏性变更。
> - **两处参数调整**：`Trainer.train()` 移除了 `batch_size`（内部自动分块）；`Tokenizer(..., prune=True)` 更名为 `Tokenizer(..., drop_dead=True)`。
> - **`order` 语义**：`Trainer(order=...)` 表示 Prune 阶段优化的语言模型阶数（默认 `1` 为 1 阶 LOO，`>= 2` / `'inf'` 需 `any-gram>=0.1.3`），与 `0.9.3` 及更早版本已移除的 BNLM `order` 无关；`0.9.4` 起的默认 `order=1` 训练结果因引入文档级 LOO 而与 `0.9.4` 不同（留出集压缩率与 `BPB-1` 均更优）。

---

## 二、训练指南（`Trainer`）

### 1. 语料格式：必须可重复迭代

BytePiece 采用自下而上的 **Grow-and-Prune** 最小熵训练算法，需要支持多轮读取语料：对于 4 GB 以内的语料，第 0 轮完成读取与 NFC 归一化后会自动缓存在紧凑的内存块中，后续轮次全程在内存中高速运行；超过 4 GB 的超大语料会自动溢盘至匿名临时文件顺序流式读取，保持内存平稳可控。为了保证接口一致且兼容超限流式回退，**`texts` 不能是一次性 Generator**，请传入 `list` 或实现了 `__iter__` 的流式读取类：

```python
import json

class JsonlCorpus:
    def __init__(self, path):
        self.path = path

    def __iter__(self):
        with open(self.path, encoding='utf-8') as f:
            for line in f:
                yield json.loads(line)['text']
```

### 2. 核心参数

`Trainer` 的训练目标可以统一写成一个约束优化问题：

$$\min_V \text{BPB-}n(V)\qquad\text{s.t.}\qquad |V|\leq K,\quad B/\text{tok}(V)\geq C$$

其中 $`V`$ 是待学习的词表；目标 $`\text{BPB-}n(V)`$ 是训练语料在该词表下的文档级留一（LOO）每字节交叉熵，阶数 $`n`$ 由 `order` 指定（默认 $`n = 1`$，传 `'inf'` 即 $`n = \infty`$）；$`B`$ 是训练语料的总 UTF-8 字节数，$`\text{tok}(V)`$ 是切分后的总 token 数。三个核心参数与公式一一对应：`order` 决定优化几阶目标，`max_vocab_size` 对应词表上限 $`K`$（控制词表与 Embedding 规模），`min_compression` 对应压缩率下限 $`C`$（控制切出的 token 总量，即下游训练算力开销）；不传 `min_compression` 即不约束压缩率，仅传 `min_compression` 而不传 `max_vocab_size` 即不约束词表大小，两者同时传入则施加双约束。完整推导见 [algorithm.md](algorithm.md) 3.4～3.5 节。

| 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `max_vocab_size` | `10000`* | 词表上限 $`K`$（不等式约束 $`\lvert V \rvert \le K`$）；传列表（如 `[50000, 100000]`）可按传入顺序一次导出多个尺寸，每一档均与单独训练严格逐位一致。仅指定 `min_compression` 时默认不设显式词表上限（受引擎结构上限 $`2^{20} - 1`$ 约束） |
| `min_compression` | `None` | 目标最小训练压缩率 $`C`$（UTF-8 bytes/token，须 $`\ge 1.0`$，可传列表多档导出）。单独指定时在满足 $`B/\text{tok}(V) \geq C`$ 下最小化 $`\text{BPB-}n`$ 并自动确定最优词表大小；与 `max_vocab_size` 同时指定时施加双约束（冲突时优先保 $`\lvert V \rvert \le K`$ 并最大化压缩率） |
| `max_piece_length` | `36` | 候选词最大字节数；设为 `None` 或 `math.inf` 表示不限 |
| `isolate_digits` | `False` | `True` 时将所有 Unicode 十进制数字强制切为单字符（开启后 LOO 统计以非数字片段为边界） |
| `ensure_unicode` | `True` | `True` 时保证所有多字节词片均可独立解码为合法 Unicode（不会切出半个汉字或非法字节片段） |
| `special_tokens` | `None` | 训练期预留的特殊符号（见下节） |
| `order` | `1` | 优化的语言模型阶数：`1` 为默认 1 阶模式（零外部依赖，速度最快、压缩率最高）；正整数 $`\ge 2`$ 或 `'inf'` 为高阶模式（需 `any-gram>=0.1.3`），优化更贴合下游大语言模型的高阶 $`\text{BPB-}n`$ / $`\text{BPB-}\infty`$ |
| `workers` | `1` | C++ 工作线程数（共享内存，结果与线程数完全无关、严格确定） |
| `verbose` | `True` | `True` 时向 `stderr` 输出阶段进度日志（Grow 阶段每轮与 Prune 阶段结束打印耗时汇总，超过 30 秒的阶段每 30 秒打印一次进度）；`False` 完全静默 |

*\*仅当 `max_vocab_size` 与 `min_compression` 均未提供时，`max_vocab_size` 默认为 `10000`；仅提供 `min_compression` 时，`max_vocab_size` 默认不设上限。*

> [!NOTE]
> 由于 Prune 阶段的文档级 LOO 剪枝会自动清除删后降熵的过拟合/有害词，并迭代消除“重切分后频次为 0”的死词（`drop_dead`），最终词表可能小于 `max_vocab_size`；同时 `Trainer` 始终保底保留全部 256 个单字节（实际词表下限为 `259 + 预留特殊符号数`），保证任意文本均可无 `<unk>` 无损编码。若直接向 `Tokenizer` 传入缺少单字节的自定义词表，遇到无法切分的文本时（含批量模式）会抛出带样本下标的 `ValueError`，不会静默丢弃文本。

### 3. 训练期预留特殊符号 ID

如果训练后还要添加 Chat/FIM 控制符，推荐在 `Trainer` 中直接声明 `special_tokens`：

```python
from bytepiece import Trainer, AddedToken

corpus = ['今天天气不错', 'Hello world!']
tokenizer = Trainer(
    max_vocab_size=1000,
    special_tokens=['<|im_start|>', '<|im_end|>', AddedToken('<|endoftext|>', atomic=False)],
).train(corpus, workers=4, verbose=False)

print(tokenizer.special_tokens['<|im_start|>'])  # 3（固定紧接在 <pad>/<bos>/<eos> 之后）
```

这样做有两个好处：
- **严格守住词表上限**：预留符号计入 `max_vocab_size`（$`\lvert V \rvert \le K`$），不会在训练后把词表撑大到 `100003+`；
- **ID 跨尺寸稳定**：一次导出 `[100000, 50000]` 两个词表时，控制符 ID 始终是 `3, 4, 5...`。

### 4. 高阶训练与固定最小压缩率（`order` / `min_compression`）

默认 `order=1` 以零外部依赖的 1 阶文档级 LOO 闭式优化交叉熵（$`\text{BPB-1}`$）。如果希望词表更好地契合下游大语言模型的条件预测（降低高阶 $`\text{BPB-}n`$ 乃至 $`\text{BPB-}\infty`$），可安装可选依赖 `pip install -U "any-gram>=0.1.3"`，并向 `Trainer` 传入 `order=6` 或 `order='inf'`；`min_compression` 同时支持 `order=1` 与高阶模式，且接受列表进行多档导出：

```python
from bytepiece import Trainer

corpus = [
    '今天天气还行，我们出去散步吧。',
    '今天的天气真好，适合出去散步！',
    '这是一家不错的餐厅，推荐给大家。',
    '这个主意不错，大家都觉得很可行。',
]
tokenizer = Trainer(max_vocab_size=300, order='inf').train(corpus, workers=4, verbose=False)
assert tokenizer.decode(tokenizer.encode('今天天气不错')) == '今天天气不错'
# 也可直接固定最小压缩率（自动确定最优词表大小）
tok_c = Trainer(min_compression=2.0, order='inf').train(corpus, workers=4, verbose=False)
assert tok_c.decode(tok_c.encode('今天天气不错')) == '今天天气不错'
```

如何按使用场景选择参数：

| 使用目标 | 推荐配置 | 说明 |
| :--- | :--- | :--- |
| 极速训练、最高压缩率、零额外依赖 | `Trainer(max_vocab_size=64000)` | 默认 `order=1`，在 $`\lvert V \rvert \le K`$ 下最小化 $`\text{BPB-1}`$ 并自动去除单文档过拟合词 |
| 面向下游大语言模型、追求最低高阶 BPB | `Trainer(max_vocab_size=64000, order='inf')` | 自动清除割裂上下文共享的过度粘连长词，词表自然收敛至 $`\lvert V \rvert \le K`$ 内的最优子集 |
| 固定训练压缩率（对齐 LLM token 算力预算） | `Trainer(min_compression=4.0, order='inf')` | 在满足 $`B/\text{tok}(V) \geq C`$ 下最小化高阶 BPB 并自动确定词表大小，可再加 `max_vocab_size` 施加双约束 |

无论选择哪种模式，最终产出的都是标准的 BytePiece Unigram 分词器，推理速度、文件格式与完美采样完全一致（数学原理见 [algorithm.md](algorithm.md) 第 3 节）。

### 5. 从外部词频表导入

已有统计好的 `{词: 频次}` 字典（频次须为正整数）时，无需重新训练，向 `Tokenizer` 传入 `drop_dead=True` 即可自动完成 Unigram 死词消除并补齐全部 256 个单字节（保证任意文本可无损编码），直接得到可用的 `Tokenizer`：

```python
from bytepiece import Tokenizer
import tempfile, os

tok = Tokenizer({'你好': 100, '世界': 80, 'hello': 50}, drop_dead=True)
assert tok.decode(tok.encode('你好世界')) == '你好世界'

with tempfile.TemporaryDirectory() as d:
    path = os.path.join(d, 'external.bpk')
    tok.save(path)
    assert Tokenizer(path).encode('你好世界') == tok.encode('你好世界')
```

---

## 三、分词与批处理（`Tokenizer`）

### 1. 基础接口

```python
from bytepiece import Tokenizer

tok = Tokenizer()  # 不传参数时得到一个包含全部 256 单字节的分词器
text = '今天天气不错'

pieces = tok.tokenize(text)          # 普通词片为 bytes，已注册 AddedToken 为其原始 str
ids = tok.encode(text)               # list[int]
ids_iter = tok.encode(text, iter=True)  # 惰性迭代器
assert tok.decode(ids) == text

first_id = tok.piece_to_id(pieces[0])
assert first_id == ids[0]
assert tok.id_to_piece(first_id) == pieces[0]
assert tok.pieces_to_ids(pieces) == ids
assert tok.ids_to_pieces(ids) == pieces
print(tok.piece_score(pieces[0]))    # 该词片的对数概率 log(p)
```

编码输入可以是 `str`（自动做 NFC 归一化后转 UTF-8）或原始 `bytes`。直接从内存词表构建 `Tokenizer` 时须传入 `{词片: 频次}` 字典（键支持 `str` 或 `bytes`，值为正有限数），传入空字典 `{}` 则得到仅含 `0/1/2` 三个内置元符号的分词器。

### 2. 确定性 Viterbi 与随机采样（`alpha`）

- `alpha=-1`（默认，或任意负数）：走标准 Viterbi 最大概率路径，结果完全确定；
- `alpha>=0`：走**完美采样（Subword Regularization）**，严格按各切分路径的后验玻尔兹曼分布 $`P(w) \propto \exp(\alpha S(w))`$ 采样。`alpha=0` 在所有合法切分上均匀采样；`alpha` 越大分布越集中于最优切分（但 token 数更少、切分更长），可用于训练数据增强。`alpha` 必须为有限数值，传入 `NaN` 或 `±inf` 会抛出 `ValueError`。

```python
from bytepiece import Tokenizer

tok = Tokenizer({b'ab': 10, b'bc': 10, **{bytes([i]): 1 for i in range(256)}})
tok.set_seed(42)
a = tok.encode('abcabc', alpha=0.5)
tok.set_seed(42)
b = tok.encode('abcabc', alpha=0.5)
assert a == b  # 相同种子结果可复现
```

### 3. 多线程批处理与零拷贝输出

```python
from bytepiece import Tokenizer

tok = Tokenizer()
texts = ['今天天气不错', 'Hello world!']

batch_ids = tok.encode_batch(texts, num_threads=4)
batch_pieces = tok.tokenize_batch(texts, num_threads=4)
assert tok.decode_batch(batch_ids) == texts

# 零拷贝 NumPy 接口：避免为百万级 token 创建 Python int/list 对象
flat_ids, offsets = tok.encode_batch_flat(texts, num_threads=4)
first_doc_ids = flat_ids[offsets[0]:offsets[1]]
assert first_doc_ids.tolist() == batch_ids[0]
```

`num_threads <= 0`（默认 `-1`）时按机器核心数自动并行，并根据批次总字节数收敛实际线程数（小批量不产生空转线程开销）。采样模式下，每条文本按下标派生独立随机种子，**批处理结果与线程数无关**。

---

## 四、特殊符号完全指南

### 1. 内置元符号与正交双属性

BytePiece 固定保留 `0=<pad>`、`1=<bos>`、`2=<eos>`。它们**默认不会自动插入，也不会在输入文本中按字面量匹配**，只在你显式传 `add_bos=True / add_eos=True` 或通过模板插入时出现。

对于额外注册的符号，BytePiece 用两个正交开关控制行为：
- **`atomic`**：是否在输入文本中作为不可分割的整体匹配；
- **`special`**：是否属于控制符号（`decode(skip_special_tokens=True)` 时跳过，并计入 `special_tokens` / `all_special_ids`）。

`AddedToken` 中的 `content`、`lstrip`、`rstrip`、`atomic`、`special` 控制实际行为；`single_word` 与 `normalized` 仅为兼容 HuggingFace `AddedToken` 构造签名而保留，不改变字节级匹配行为（输入文本统一先做 NFC）。

| `atomic` | `special` | 语义 | 注册方式 |
| :--- | :--- | :--- | :--- |
| `True` | `True` | **控制符**：原文原子匹配，解码跳过 | `add_special_tokens(['<\|im_start\|>'])` |
| `True` | `False` | **原子词**：原文原子匹配，解码保留 | `add_tokens(['OpenAI o3'])` |
| `False` | `True` | **纯结构符**：绝不在原文匹配（零开销防注入），仅按 ID 插入，解码跳过 | `add_special_tokens(['<\|eot\|>'], atomic=False)` |
| `False` | `False` | 普通 Unigram 词片 | 训练得到 |

```python
from bytepiece import Tokenizer, AddedToken

tok = Tokenizer()
tok.add_special_tokens(['<|im_start|>'])
tok.add_tokens(['OpenAI o3'])
tok.add_special_tokens([AddedToken('<|eot|>', atomic=False)])

c_id = tok.piece_to_id('<|im_start|>')
w_id = tok.piece_to_id('OpenAI o3')
e_id = tok.piece_to_id('<|eot|>')

ids = tok.encode('<|im_start|>OpenAI o3<|eot|>')
assert c_id in ids and w_id in ids and e_id not in ids
assert tok.decode([c_id, w_id, e_id]) == 'OpenAI o3'
assert tok.decode([c_id, w_id, e_id], skip_special_tokens=False) == '<|im_start|>OpenAI o3<|eot|>'
```

### 2. 新增与修改规则

- **输入形式**：单个 `str` / `AddedToken`、列表（自动从当前 `vocab_size` 递增分配空闲 ID），或字典 `{'<|sp|>': 1000}`（显式指定 ID）。
- **空白剥离**：`AddedToken('<|sp|>', lstrip=True, rstrip=True)` 会在匹配时吞掉左右两侧的 ASCII 空白。
- **幂等与覆盖**：列表形式重复添加同名字符串会直接跳过（不修改已有属性）；字典形式显式指定同名字符串会覆盖其 ID 与属性。空字符串或负数 ID 会直接抛出 `ValueError`。
- **ID 安全校验**：显式指定的 ID 若已被普通词片占用、与非同名内置 `0/1/2` 冲突、或被多个不同符号共享，会直接抛出 `ValueError`，且不会破坏原有分词器状态。

### 3. 编码时的白名单、黑名单与防注入

```python
from bytepiece import Tokenizer

tok = Tokenizer()
tok.add_special_tokens(['<a>', '<b>'])
a_id = tok.piece_to_id('<a>')

# 1. 按普通文本切分（不识别任何额外符号）：
assert a_id not in tok.encode('x<a>y', split_special_tokens=True)

# 2. 白名单：只把 <a> 当特殊符号，<b> 按普通文本切分：
ids = tok.encode('x<a>y<b>z', allowed_special={'<a>'})
assert a_id in ids

# 3. 黑名单：遇到 <b> 抛出 ValueError，报错会指出符号名、字节偏移（批量时含样本下标）：
try:
    tok.encode('x<b>y', disallowed_special={'<b>'})
except ValueError as e:
    print(e)

# 4. 预训练语料清洗的严格防注入模式（等价 tiktoken 默认行为）：
try:
    tok.encode('x<a>y', allowed_special=set(), disallowed_special='all')
except ValueError:
    print('blocked!')
```

### 4. 与主流库的默认行为差异

| 行为 | BytePiece | tiktoken | HF `tokenizers` | SentencePiece |
| :--- | :--- | :--- | :--- | :--- |
| 原文命中已注册控制符 | 默认切为原子 token | **默认抛错** | 切为原子 token | `USER_DEFINED` 匹配，`CONTROL` 不匹配 |
| 关闭原子匹配 | `split_special_tokens=True` | `encode_ordinary()` | `add_special_tokens=False` **关不掉** | 无运行时开关 |
| 默认解码 | 跳过控制符 | 保留全部字面量 | 跳过控制符 | 丢 `CONTROL`，留 `USER_DEFINED` |

---

## 五、下游训练管线

### 1. 双句模板（`TemplateProcessor`）

模板中 `$A`（或 `$0`）代表第一句，`$B`（或 `$1`）代表第二句，特殊符号后加 `:1` 可指定 `token_type_ids`：

```python
from bytepiece import Tokenizer, TemplateProcessor

tok = Tokenizer()
tok.post_processor = TemplateProcessor(
    single='<bos> $A <eos>',
    pair='<bos> $A <eos> <eos> $B:1 <eos>:1',
)
ids, type_ids = tok.encode_pair('你好', '世界', return_token_type_ids=True)
assert ids[0] == 1 and ids[-1] == 2
assert type_ids[-2] == 1 and type_ids[-1] == 1
```

### 2. 结构化输出：截断、填充、Offset 与张量

直接调用 `tokenizer(...)` 即可启用类似 HuggingFace 的结构化输出：

```python
from bytepiece import Tokenizer

tok = Tokenizer()
batch = tok(
    ['你好', '今天天气真不错呀我们出去玩吧'],
    padding='max_length',
    pad_to_multiple_of=8,
    truncation=True,
    max_length=16,
    return_offsets=True,
    return_tensors='np',  # 可选 'np' / 'pt'
)
print(batch['input_ids'].shape)      # (2, 16)
print(batch['attention_mask'][0])    # 单字节词表下'你好'占 6 个 token，前 6 个为 1，其余 padding 为 0
print(batch['offset_mapping'][0][0]) # [0 1]，即第一个字符的区间 (0, 1)，默认字符级（自动对齐 NFC）
```

- **截断开关与方向**：由 `Tokenizer(truncation_side='right' | 'left')` 控制；直接传 `max_length` 默认启用截断，显式传 `truncation=False` 则只把 `max_length` 用作填充目标而不截断，传 `truncation=True` 时必须提供 `max_length`；
- **`max_length` 含特殊符号**：长度上限包含 `add_bos/add_eos` 及 `TemplateProcessor` 插入的特殊符号。右截断在 `max_length >= 特殊符号数` 时保留全部特殊符号并截断正文；左截断始终保留完整序列末尾的 `max_length` 个 token；当 `max_length` 小于特殊符号数时，两侧均严格截取前/后 `max_length` 个 token；
- **滑窗溢出**：传入 `return_overflowing_tokens=True, stride=4`（需满足 `0 <= stride < max_length`）可返回重叠窗口。右截断时主序列为首窗口、溢出窗口向右推进；左截断时与 HuggingFace 一致，主序列为末尾窗口、溢出窗口向左回退；
- **Padding 方向与填充 ID**：由 `Tokenizer(padding_side='right' | 'left', pad_token_id=0)` 控制，批量 Padding 使用 `pad_token_id`；内置 `bos_token_id` / `eos_token_id` 固定为 `1` / `2`，显式传入其他值会抛出 `ValueError`；
- **Offset 类型**：`offset_type='char'`（默认，映射回原字符串字符区间）或 `'byte'`（NFC 后 UTF-8 字节区间），传入其他值会抛出 `ValueError`。

### 3. Fill-in-the-Middle（FIM）

```python
from bytepiece import Tokenizer, FIMProcessor

tok = Tokenizer()
fim = FIMProcessor(format='psm').register(tok)  # 也支持 format='spm'
ids = tok.encode_fim('def add(a, b):\n    ', 'return c', middle='a + b\n', fim_processor=fim)
print(tok.decode(ids, skip_special_tokens=False))
```

> 若调用 `encode_fim` 时省略 `fim_processor`，会自动使用默认 `FIMProcessor()` 并向当前分词器注册 `<|fim_prefix|>`、`<|fim_suffix|>`、`<|fim_middle|>` 三个特殊符号（首次调用会使 `vocab_size` 增加 3）。

### 4. 对话模板与 SFT 回答掩码（`apply_chat_template`）

支持 HuggingFace 风格的 Jinja2 模板（需 `pip install jinja2`）或 Python 函数。对于 SFT 训练，使用原生 `{% generation %}...{% endgeneration %}` 包裹 assistant 回复部分，即可直接拿到只对回答区间计算 loss 的 `assistant_masks`：

```python
from bytepiece import Tokenizer

tok = Tokenizer()
tok.add_special_tokens(['<|im_start|>', '<|im_end|>'])
tok.chat_template = (
    "{% for m in messages %}<|im_start|>{{ m['role'] }}\n"
    "{% if m['role'] == 'assistant' %}{% generation %}{{ m['content'] }}<|im_end|>\n{% endgeneration %}"
    "{% else %}{{ m['content'] }}<|im_end|>\n{% endif %}{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)
messages = [
    {'role': 'user', 'content': '你好'},
    {'role': 'assistant', 'content': 'hello'},
]

# 推理时：只渲染到 assistant 开头
prompt_ids = tok.apply_chat_template(messages[:1], add_generation_prompt=True)

# 训练时：返回 input_ids、attention_mask、assistant_masks
out = tok.apply_chat_template(messages, return_assistant_tokens_mask=True)
assert len(out['input_ids']) == len(out['assistant_masks'])
assert sum(out['assistant_masks']) > 0

# 若当前对话只有 user/system（尚无 assistant 回复），掩码全为 0，不会报错；
# 仅当模板本身不包含 {% generation %} 标签时才会抛出 ValueError。
prompt_out = tok.apply_chat_template(messages[:1], add_generation_prompt=True,
                                     return_assistant_tokens_mask=True)
assert sum(prompt_out['assistant_masks']) == 0
```

### 5. 流式增量解码

自回归生成时，多字节汉字可能被拆在多个 token 中逐个输出。`IncrementalDecoder` 会缓存不完整的 UTF-8 字节，凑齐完整字符后再吐出：

```python
from bytepiece import Tokenizer

tok = Tokenizer()
ids = tok.encode('你好世界')
chunks = list(tok.decode_stream(ids))
assert ''.join(chunks) == '你好世界'
```

---

## 六、模型保存与生态对接

### 1. 三种保存方式对比

| 方式 | 保存内容 | 加载速度 | 适用场景 |
| :--- | :--- | :--- | :--- |
| `tok.save('x.bpk')` | 词表 + 原始频数 + 预建双数组 Trie + 全部 Added Token（原生二进制，逐位无损） | **毫秒级（默认 mmap 零拷贝）** | 单文件部署、大词表 |
| `tok.save('x.json')` | 可读 JSON：`{base64词片: [id, 可读文本, 原始频数]}`（仅词表，不含 Added Token / 特殊符号元数据） | 较慢（需现场建 Trie） | **用文本编辑器人工审查词片与词频**（旧版 `.model` 文件也可直接读取） |
| `tok.save_pretrained(dir, save_hf=True)` | `bytepiece.bpk` + 配置/后处理器/Chat 模板（可选导出 `tokenizer.json`） | **毫秒级** | 完整分发、对接 HF 生态（**推荐**） |

```python
from bytepiece import Tokenizer, TemplateProcessor
import tempfile, os, pickle

tok = Tokenizer({'今天': 100, '天气': 80, '不错': 60}, drop_dead=True)

with tempfile.TemporaryDirectory() as d:
    bpk = os.path.join(d, 'model.bpk')
    tok.save(bpk)
    assert Tokenizer(bpk).to_bytes() == tok.to_bytes()

    js = os.path.join(d, 'model.json')
    tok.save(js)  # 可直接用文本编辑器打开查看词片、ID 与原始频数
    assert Tokenizer(js).to_bytes() == tok.to_bytes()  # 原始频数无损往返，分数严格逐位一致

    tok.add_special_tokens(['<|im_start|>'])
    tok.post_processor = TemplateProcessor('<bos> $A <eos>')
    tok.save_pretrained(d, save_hf=True)
    loaded = Tokenizer.from_pretrained(d)
    assert loaded.encode('你好') == tok.encode('你好')

# 支持 pickle，可直接传给多进程 DataLoader / spawn 子进程
cloned = pickle.loads(pickle.dumps(tok))
assert cloned.encode('你好') == tok.encode('你好')
```

> 加载 `.bpk` 时默认使用 `mmap` 只读映射（多进程共享物理内存）；如需读入普通内存，传 `Tokenizer('x.bpk', mmap=False)`。`.bpk` 与 JSON 均完整保留词表的**原始整数频数**（可通过 `piece_count()` 查询），因此无论从 `Trainer`、`.bpk`、`pickle` 还是 JSON 出发，导出的 JSON 文件完全相同，加载时按原始频数确定性归一化为对数得分，`JSON ↔ BPK` 往返后的词片、ID、频数与对数得分均**严格逐位一致**。JSON 采用**每行一个词条**的紧凑排版，仅保存 Unigram 词表（不含后加的 Added Token 与后处理器，完整保存请用 `.bpk` 或 `save_pretrained`）；当从浮点权重或不含频数的旧版 `.bpk` 构建时，JSON 第三列回退为归一化概率 $`p_w`$，加载时自动兼容。

### 2. 导出 HuggingFace 与 SentencePiece

```python
from bytepiece import Tokenizer
import tempfile, os

tok = Tokenizer()
tok.add_special_tokens(['<|im_start|>'])
tok.add_tokens(['OpenAI o3'])

hf_tok = tok.to_hf_tokenizer()       # tokenizers.Tokenizer (Unigram + NFC + ByteLevel)
hf_fast = tok.to_transformers()      # transformers.PreTrainedTokenizerFast

with tempfile.TemporaryDirectory() as d:
    hf_path = os.path.join(d, 'tokenizer.json')
    sp_path = os.path.join(d, 'sp.model')
    tok.convert_to_hf(hf_path)
    tok.convert_to_sentencepiece(sp_path)
```

导出的语义映射：
- **HuggingFace**：`special=True` 转为 `HFAddedToken(special=True)`，`special=False` 转为普通 added token；主词表通过 GPT-2 字节到 Unicode 映射配合无正则 `ByteLevel` 预处理器实现无损对齐（换行符作为普通字节处理，无需额外正则预切分）。
- **SentencePiece**：`atomic=True` 映射为 `USER_DEFINED`，`atomic=False` 映射为 `CONTROL`；启用 `byte_fallback` 与 `split_by_whitespace=False`，跨空格词片也能完整原子匹配（SP 词表内空格显示为 `▁`）。导出时会自动补齐全部 256 个 `<0xXX>` 字节词片；若原词表存在非 UTF-8 词片或与 `▁` / `<0xXX>` 重名的词片，对应槽位会写为 `<unused_i>` 占位符以保持 ID 对齐（合法 UTF-8 文本仍可无损编解码；注意 SP 引擎自身会将非法 UTF-8 输入字节替换为替换字符 `U+FFFD`）。若注册的 AddedToken 与 `<unk>` / `<s>` / `</s>` / `<0xXX>` 等保留名冲突，会抛出 `ValueError`。

---

## 七、公开 API 速查

| 名称 | 作用 |
| :--- | :--- |
| `Trainer(...)` / `train()` | 训练词表并直接返回 `Tokenizer`（多尺寸时返回 `list[Tokenizer]`） |
| `Tokenizer(pieces, drop_dead=...)` / `from_bytes()` / `load_mmap()` / `from_pretrained()` | 从词频字典（可选去死词）、JSON、二进制缓冲区或目录加载分词器 |
| `save()` / `to_bytes()` / `save_pretrained()` | 保存 `.bpk` 二进制、可读 JSON 词表或完整配置目录 |
| `encode()` / `encode_pair()` / `encode_batch()` / `encode_batch_flat()` / `set_seed()` | 单条、双句、多线程批量及零拷贝 NumPy 编码，以及随机采样种子设置 |
| `tokenize()` / `tokenize_batch()` | 返回词片序列（普通词片为 `bytes`，Added Token 为 `str`） |
| `decode()` / `decode_batch()` / `stream_decoder()` / `decode_stream()` | 批量或流式增量解码 |
| `piece_to_id()` / `id_to_piece()` / `pieces_to_ids()` / `ids_to_pieces()` / `piece_score()` / `piece_count()` | 词片与 ID 互查、查看对数概率与原始频数（无频数时为 `0`） |
| `add_special_tokens()` / `add_tokens()` / `get_special_tokens()` / `get_added_tokens()` | 注册与查询特殊符号 / 原子词 |
| `special_tokens` / `all_special_ids` / `is_special_token_id()` / `vocab_size` | 词表与特殊符号属性查询 |
| `AddedToken` / `TemplateProcessor` / `FIMProcessor` | 符号属性定义、单双句模板、FIM 拼装 |
| `encode_fim()` / `apply_chat_template()` | FIM 编码、对话渲染与 `assistant_masks` |
| `to_hf_tokenizer()` / `to_transformers()` / `convert_to_hf()` / `convert_to_sentencepiece()` | 导出 HuggingFace / SentencePiece 生态 |
