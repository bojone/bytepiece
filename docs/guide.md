[首页](../README.md) · **指南** · [原理](algorithm.md) · [实现](implementation.md) · [基准](benchmarks.md) · [模型](../models/README.md) · [日志](CHANGELOG.md) · [测试](../tests/README.md) &nbsp;|&nbsp; [English](guide_en.md)

# BytePiece 使用指南

[安装](#一安装与快速上手) · [训练](#二训练指南trainer) · [分词](#三分词与批处理tokenizer) · [特殊符号](#四特殊符号完全指南) · [下游管线](#五下游训练管线) · [保存与导出](#六模型保存与生态对接) · [API](#七公开-api-速查)

## 一、安装与快速上手

通过 pip 安装（Python 3.8+，运行时仅依赖 `numpy`；从源码安装仅需 C++17 编译器）：

```bash
pip install -U bytepiece
```

<details>
<summary>可选依赖与源码安装</summary>

| 用途 | 安装命令 |
| :--- | :--- |
| 高阶剪枝 | `pip install -U "bytepiece[high-order]"`（包含 `any-gram>=0.2.0`） |
| Jinja 对话模板 | `pip install jinja2` |
| Hugging Face JSON | `pip install tokenizers` |
| Transformers 适配器 | `pip install transformers` |
| SentencePiece 导出 | `pip install sentencepiece protobuf` |

从源码安装：在仓库根目录执行 `pip install .`。使用 Python 函数作为对话模板时不需要 Jinja2。

</details>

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
print([p.decode() for p in tokenizer.ids_to_pieces(ids)])
```

输出（即便只有 4 句话，也能切出 `['今天', '天气', '不错']` 三个完整的词）：

```text
[264, 265, 263]
今天天气不错
['今天', '天气', '不错']
```

> 请用不同文档训练。重复同一批句子不会增加上下文的多样性，反而可能让模型把整句当成一个词。已有模型也可以[直接加载](../models/README.md)。

<details>
<summary>从 0.9.x 升级到 1.0.0</summary>

- **模型文件完全兼容**：`1.0.0` 可直接加载 `0.6.3`～`0.9.4` 的全部 `.model` / `.json` / `.bpk` 模型；`1.0.0` 保存的 `.bpk` / `.json` 亦可在 `0.9.4` 上加载并逐 token 一致，推理 API 无破坏性变更。
- **两处参数调整**：`Trainer.train()` 移除了 `batch_size`（内部自动分块）；`Tokenizer(..., prune=True)` 更名为 `Tokenizer(..., drop_dead=True)`。
- `order` 现在指剪枝时的语言模型阶数，与旧版 BNLM 的同名参数无关。1.0.0 默认使用文档级留一法，重新训练的结果可能与 0.9.4 不同。

</details>

## 二、训练指南（`Trainer`）

### 1. 语料格式：必须可重复迭代

每轮 Grow 都要读取整份语料。请传入列表，或像下面这样实现 `__iter__`，不要传一次性生成器。引擎会缓存归一化后的文本，超过 4 GB 时自动转用临时文件。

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

`max_vocab_size` 和 `min_compression` 决定训练预算，`order` 和 `cache` 决定剪枝时如何估计预测代价。训练目标可写为：

$$
\min_V \text{BPB-}n(V)\qquad\text{s.t.}\qquad |V|\leq K,\quad B/\text{tok}(V)\geq C
$$

$`V`$ 是词表，$`B`$ 是训练文本的 UTF-8 字节数，$`\text{tok}(V)`$ 是切出的 token 总数。训练时用文档级留一法（LOO）估计每字节交叉熵。

| 参数 | 对应量 | 作用 |
| :--- | :--- | :--- |
| `order` | $`n`$ | 默认 `1`，使用内置的一阶留一评分。指定大于 1 的整数或 `'inf'` 时使用 any-gram。 |
| `cache` | — | 默认 `True`。高阶剪枝使用文档前缀缓存；设为 `False` 使用同一版本的基座。`order=1` 时此项不起作用。 |
| `max_vocab_size` | $`K`$ | 词表上限，包含内置和预留符号。实际词表可以更小。 |
| `min_compression` | $`C`$ | 训练集上 B/Tok 的下限，须为不小于 1 的有限数。留出集不受此约束。 |

- **都不指定**：默认词表上限为 10,000。仅设 `min_compression` 时不套用这个默认值，仍受引擎上限 $`2^{20}-1`$ 约束。
- **同时指定**：若无法兼顾两者，优先满足词表上限，再尽可能提高压缩率。词表至少需要 256 个单字节、3 个内置符号和全部预留符号。
- **一次导出多档**：两个列表按位置配对，不做笛卡尔积。标量或单元素列表可与多档配合；否则两个列表必须等长。只要传入列表，返回值就是按输入顺序排列的 `list[Tokenizer]`。

例如，`max_vocab_size=[32000, 64000]` 配合 `min_compression=[3.5, 4.0]` 得到两档，分别是 `(32000, 3.5)` 和 `(64000, 4.0)`。详见[算法原理](algorithm.md)第 3 节。

#### 其他训练参数

| 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `max_piece_length` | `36` | 候选词最大字节数，取正整数或 `'inf'`（`'inf'` 表示不限） |
| `isolate_digits` | `0` | `0` 无约束。正整数 `k` 将 ASCII 数字 `0`–`9` 与非数字分开，每个数字词片至多含 `k` 位；`'inf'` 将两者分开，数字词长仅受 `max_piece_length` 限制。 |
| `ensure_unicode` | `True` | `True` 时保证所有多字节词片均可独立解码为合法 Unicode |
| `special_tokens` | `None` | 训练期预留的特殊符号（见下节） |
| `workers` | `1` | C++ 工作线程数。高阶评分中的浮点归约顺序可能影响临界候选的排名。 |
| `verbose` | `True` | `True` 时向 `stderr` 输出阶段进度日志（Grow 阶段每轮与 Prune 阶段结束打印耗时汇总，超过 30 秒的阶段每 30 秒打印一次进度）；`False` 完全静默 |

`workers` 和 `verbose` 传给 `train()`，其余参数传给 `Trainer()`。复用训练器时，每次 `train()` 都会重新读取和检查 `max_piece_length`、`isolate_digits`、`order` 和 `cache`。

**数字分块与留一法。** 以 `abc12345def` 为例，`isolate_digits=1` 得到 `abc / 1 / 2 / 3 / 4 / 5 / def`；`2` 和 `'inf'` 都得到 `abc / 12345 / def`。每个数字块或非数字块在留一法（LOO）中各算一篇文档。设为 `2` 时，算法在数字块内自行学习切分位置，每个词片最多两位。

`max_piece_length`、`isolate_digits` 和 `order` 只接受符合范围的整数或字符串 `'inf'`。`cache` 只接受布尔值 `True` 或 `False`。传入其他值会触发 `ValueError`。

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

### 4. 选择剪枝阶数与训练预算

高阶剪枝需要 `any-gram>=0.2.0`。在 Linux 或 macOS 上首次使用时，any-gram 会调用本机的 C++17 编译器构建内核。用 `pip install -U "bytepiece[high-order]"` 安装；在源码目录可用 `pip install ".[high-order]"`。

`Trainer(order='inf')` 默认按带文档前缀缓存的无穷阶模型评估删词。留一时，基座从训练统计中扣除当前文档。缓存仍可使用本篇已读部分的词频和后缀匹配结果；先预测再更新，换篇时清空。要单独评估基座，可设置 `cache=False`。

```python
from bytepiece import Trainer

corpus = [
    '今天天气还行，我们出去散步吧。',
    '今天的天气真好，适合出去散步！',
    '这是一家不错的餐厅，推荐给大家。',
    '这个主意不错，大家都觉得很可行。',
]
trainer = Trainer(max_vocab_size=300, order='inf')
tokenizer = trainer.train(corpus, workers=4, verbose=False)
assert tokenizer.decode(tokenizer.encode('今天天气不错')) == '今天天气不错'
base = Trainer(max_vocab_size=300, order='inf', cache=False)
tok_base = base.train(corpus, workers=4, verbose=False)
assert tok_base.decode(tok_base.encode('今天天气不错')) == '今天天气不错'

trainer = Trainer(min_compression=2.0, order='inf')
tok_c = trainer.train(corpus, workers=4, verbose=False)
assert tok_c.decode(tok_c.encode('今天天气不错')) == '今天天气不错'
```

三种配置都用一阶合并收益生长词表。只设 `min_compression` 时，达到压缩率下限后，用指定阶数的基座留一代价判断何时停止生长。`cache` 仅影响随后至多两轮的高阶删词评分。它与训练器为减少语料重读而使用的内存缓存相互独立。

各次训练都返回标准 `Tokenizer`。`.bpk` 保存最终词表，分词、采样和解码只使用 BytePiece。训练时的缓存开关和评测语言模型的缓存开关可以分别设置，见[高阶剪枝对照](benchmarks.md#21-高阶语言模型剪枝)。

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

## 三、分词与批处理（`Tokenizer`）

### 1. 基础接口

```python
from bytepiece import Tokenizer

tok = Tokenizer()  # 不传参数时得到一个包含全部 256 单字节的分词器
text = '今天天气不错'

pieces = tok.tokenize(text)  # 普通词片为 bytes，注册符号为 str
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

`alpha` 是逆温度。采样时，路径 $`w`$ 的概率正比于 $`\exp(\alpha S(w))`$，其中 $`S(w)`$ 是路径的对数得分。

| `alpha` | 行为 |
| :--- | :--- |
| 负数（默认 `-1`） | 确定性 Viterbi 分词，选择得分最高的路径。 |
| `0` | 在所有合法切分中均匀采样。 |
| 正数 | 按路径得分采样。值越大，分布越集中于高分路径。 |

`alpha` 必须是有限数；`NaN` 和 `±inf` 会触发 `ValueError`。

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

## 四、特殊符号完全指南

### 1. 内置元符号与正交双属性

BytePiece 固定保留 `0=<pad>`、`1=<bos>`、`2=<eos>`。它们**默认不会自动插入，也不会在输入文本中按字面量匹配**，只在你显式传 `add_bos=True / add_eos=True` 或通过模板插入时出现。

对于额外注册的符号，BytePiece 用两个正交开关控制行为：
- **`atomic`**：是否在输入文本中作为不可分割的整体匹配；
- **`special`**：是否属于控制符号（`decode(skip_special_tokens=True)` 时跳过，并计入 `special_tokens` / `all_special_ids`）。

`AddedToken` 中的 `content`、`lstrip`、`rstrip`、`atomic`、`special` 控制实际行为；`single_word` 与 `normalized` 仅为兼容 HuggingFace `AddedToken` 构造签名而保留，不改变字节级匹配行为（输入文本统一先做 NFC）。

| `atomic` | `special` | 在原文中整体匹配 | 默认解码 | 用途 |
| :--- | :--- | :--- | :--- | :--- |
| `True` | `True` | 是 | 跳过 | 控制符 |
| `True` | `False` | 是 | 保留 | 原子词 |
| `False` | `True` | 否 | 跳过 | 仅由 ID 插入的结构符 |
| `False` | `False` | 否 | 保留 | 普通词片，由模型切分 |

例如，若结束标记只能由模板插入，将它注册为 `atomic=False, special=True`。即使用户输入了相同的字面量，也不会命中这个控制符 ID。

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
literal = tok.decode([c_id, w_id, e_id], skip_special_tokens=False)
assert literal == '<|im_start|>OpenAI o3<|eot|>'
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

# 3. 命中 <b> 时，异常会指出符号名、字节偏移与批次内下标。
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

| 库 | 命中控制符 | 如何关闭原子匹配 | 默认解码 |
| :--- | :--- | :--- | :--- |
| BytePiece | 默认切为原子 token | `split_special_tokens=True` | 跳过控制符 |
| tiktoken | **默认抛错** | `encode_ordinary()` | 保留全部字面量 |
| HF `tokenizers` | 切为原子 token | `add_special_tokens=False` **关不掉** | 跳过控制符 |
| SentencePiece | `USER_DEFINED` 匹配，`CONTROL` 不匹配 | 无运行时开关 | 丢 `CONTROL`，留 `USER_DEFINED` |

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
print(batch['attention_mask'][0])     # 6 个 1，随后是填充用的 0
print(batch['offset_mapping'][0][0])  # [0 1]：第一个字符的区间
```

- **截断开关与方向**：由 `Tokenizer(truncation_side='right' | 'left')` 控制；直接传 `max_length` 默认启用截断，显式传 `truncation=False` 则只把 `max_length` 用作填充目标而不截断，传 `truncation=True` 时必须提供 `max_length`；
- **`max_length` 含特殊符号**：长度上限包含 `add_bos/add_eos` 及 `TemplateProcessor` 插入的特殊符号。右截断在 `max_length >= 特殊符号数` 时保留全部特殊符号并截断正文；左截断始终保留完整序列末尾的 `max_length` 个 token；当 `max_length` 小于特殊符号数时，两侧均严格截取前/后 `max_length` 个 token；
- **滑窗溢出**：传入 `return_overflowing_tokens=True, stride=4`（需满足 `0 <= stride < max_length`）可返回重叠窗口。右截断时主序列为首窗口、溢出窗口向右推进；左截断时与 HuggingFace 一致，主序列为末尾窗口、溢出窗口向左回退；
- **填充与掩码**：`padding_side` 控制左填充或右填充，`pad_token_id` 默认为 `0`。批量输出的 `attention_mask` 与每行的 `input_ids` 逐项对应：实际 token 为 `1`，填充位置为 `0`。关闭填充时，各行可以不同长，空文档的掩码是 `[]`。内置 `bos_token_id` 和 `eos_token_id` 固定为 `1` 和 `2`；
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
    "{% if m['role'] == 'assistant' %}"
    "{% generation %}{{ m['content'] }}<|im_end|>\n{% endgeneration %}"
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

## 六、模型保存与生态对接

### 1. 三种保存方式对比

| 格式 | 保存内容 | 用途 |
| :--- | :--- | :--- |
| `.bpk` | 词表、频数、预建 Trie 和注册符号。 | 单文件部署，默认 `mmap` 加载。 |
| `.json` | 可读词表与频数，不含注册符号元数据。 | 检查词表；加载时重建 Trie。 |
| `save_pretrained()` | 二进制词表、配置、后处理器和对话模板。 | 分发完整目录；`save_hf=True` 可同时导出 HF JSON。 |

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
    assert Tokenizer(js).to_bytes() == tok.to_bytes()

    tok.add_special_tokens(['<|im_start|>'])
    tok.post_processor = TemplateProcessor('<bos> $A <eos>')
    tok.save_pretrained(d, save_hf=True)
    loaded = Tokenizer.from_pretrained(d)
    assert loaded.encode('你好') == tok.encode('你好')

# 支持 pickle，可直接传给多进程 DataLoader / spawn 子进程
cloned = pickle.loads(pickle.dumps(tok))
assert cloned.encode('你好') == tok.encode('你好')
```

**映射与内存。** `Tokenizer('x.bpk')` 默认以只读方式映射文件，多个进程可共享物理页。需要把文件读入普通内存时，用 `Tokenizer('x.bpk', mmap=False)`。若自行将 `mmap` 对象传给 `Tokenizer.from_bytes()`，请先释放引用该映射的分词器，再关闭映射。

**频数与得分。** `.bpk` 和 JSON 都能保留训练得到的原始整数频数，可用 `piece_count()` 查询。JSON 每行保存一个词条，加载时由频数恢复对数得分。对于浮点权重或缺少频数的旧模型，JSON 第三列保存归一化概率 $`p_w`$。JSON 只保存 Unigram 词表；保存注册符号用 `.bpk`，连同后处理器配置一起保存用 `save_pretrained()`。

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
