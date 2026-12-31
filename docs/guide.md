[首页](../README.md) · **指南** · [原理](algorithm.md) · [实现](implementation.md) · [基准](benchmarks.md) · [模型](../models/README.md) · [日志](CHANGELOG.md) · [测试](../tests/README.md) &nbsp;|&nbsp; [English](guide_en.md)

# BytePiece 使用指南

[安装](#1-安装与快速上手) · [训练](#2-训练词表trainer) · [分词](#3-分词与批处理tokenizer) · [特殊符号](#4-特殊符号与注册词) · [下游管线](#5-下游训练管线) · [保存与导出](#6-保存加载与导出) · [API](#7-接口速查)

## 1. 安装与快速上手

BytePiece 1.0.2 需要 Python 3.8 或更高版本。基本功能只依赖 `numpy`，用 pip 安装：

```bash
pip install -U bytepiece
```

<details>
<summary>可选依赖与源码安装</summary>

| 用途 | 安装命令 |
| :--- | :--- |
| 高阶剪枝 | `pip install -U "bytepiece[high-order]"`（包含 `any-gram>=0.2.0`） |
| Jinja2 对话模板 | `pip install jinja2` |
| 导出 Hugging Face JSON | `pip install "tokenizers<1"` |
| Transformers 适配器 | `pip install transformers "tokenizers<1"` |
| 导出 SentencePiece 模型 | `pip install sentencepiece protobuf` |

从源码安装时，请先准备 C++17 编译器，再在仓库根目录运行 `pip install .`。用 Python 函数编写对话模板时可省去 Jinja2。

</details>

用 4 句话训练一个分词器，再用它编码新句子。`encode()` 返回 token ID，`decode()` 将 ID 序列还原为文本，`ids_to_pieces()` 列出每个 ID 对应的词片：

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

输出依次为 token ID、解码后的句子和 3 个词片的文本：

```text
[264, 265, 263]
今天天气不错
['今天', '天气', '不错']
```

> 训练时尽量选用上下文多样的文档。反复复制同一批句子只会增加频次，模型可能把整句学成一个词片。也可以[直接加载预训练模型](../models/README.md)。

<details>
<summary>从 0.9.x 升级到 1.0.0</summary>

- **加载模型**：`1.0.0` 可直接加载 `0.6.3`～`0.9.4` 的 `.model`、`.json` 和 `.bpk` 文件。`0.9.4` 也可加载 `1.0.0` 保存的 `.bpk` 和 `.json` 文件，得到相同的 token ID 序列。推理 API 向后兼容。
- **更新参数**：调用 `Trainer.train()` 时去掉 `batch_size`，训练器会自动分批。将 `Tokenizer(..., prune=True)` 改为 `Tokenizer(..., drop_dead=True)`。
- **重新训练**：`order` 现在指定剪枝时的语言模型阶数，与旧版 BNLM 中的同名参数含义不同。`1.0.0` 默认采用文档级留一评分，训练结果可能与 `0.9.4` 不同。

</details>

## 2. 训练词表（`Trainer`）

### 2.1 可重复迭代的语料

`train()` 接受文档列表或其他可重复迭代的对象。每项是一篇文档：`str` 先做 NFC 归一化，再编码为 UTF-8；`bytes` 直接使用原始字节。默认情况下，词片可以跨空格和换行，不能跨文档。

每轮 Grow 都要扫描整份语料。训练器先在内存中缓存处理后的字节，超过 4 GiB 时尝试转存到临时文件；若无法转存，就重新读取输入。因此每次迭代都应从头提供同一份语料。传入一次性生成器会触发 `TypeError`。下例中，`JsonlCorpus.__iter__()` 每次都重新打开文件，逐行取出 `text` 字段：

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

### 2.2 训练预算与参数

先根据下游任务选预算。`max_vocab_size` 限制词表大小；`min_compression` 通过每个 token 平均覆盖的字节数（B/Tok）限制训练集的序列长度。设词表为 $`V`$，处理后的训练语料共 $`B`$ 字节，用该词表切出 $`T`$ 个 token。两项预算分别对应

$$
|V|\le K,\qquad \left(\frac{B}{T}\ge C\iff T\le\frac{B}{C}\right).
$$

例如，1,200 万字节的训练集要求至少 4 B/Tok，对应的目标是至多 300 万个 token。固定原文时，B/Tok 越大，序列越短。衡量预测难度则用每字节比特数（BPB），越低越好。剪枝时依据文档级留一统计估计删词代价，最终词表的泛化性能用独立留出集评测。

| 参数 | 记号 | 作用 |
| :--- | :--- | :--- |
| `max_vocab_size` | $`K`$ | 词表大小的上限，取正整数。内置和预留符号都计入预算，实际词表可以更小。 |
| `min_compression` | $`C`$ | 训练集 B/Tok 的目标下限，取不小于 1 的有限数。相应的 token 预算为 $`B/C`$，只适用于训练集。 |
| `order` | $`n`$ | 默认 `1`，使用内置的一阶留一评分。从 `2` 到 `2**31 - 1` 的整数指定有限阶，`'inf'` 指定无穷阶，二者均用 any-gram 评分。 |
| `cache` | — | 默认 `True`，高阶剪枝时启用文档前缀缓存；设为 `False` 时只用同一版本的基座。`order=1` 时此项不起作用。 |

- **默认预算**：两项都省略时，词表上限为 10,000。只设 `min_compression` 时，由训练器确定词表大小，Grow 最多容纳 $`2^{20}-1`$ 个普通词片。
- **预算冲突**：优先满足词表上限，再尽量达到 B/Tok 目标。即使上限过小，训练器也会保留 256 个单字节词片、3 个内置符号和全部预留符号。剪枝时估算的 token 增量可能有偏差，实际 B/Tok 以整篇重新分词为准。
- **一次训练多档**：两项预算按位置配对。标量或单元素列表可复用于各档，否则两个列表必须等长。传入列表或元组时，即使只有一档，`train()` 也按输入顺序返回 `list[Tokenizer]`；只传标量时返回一个 `Tokenizer`。

例如，`max_vocab_size=[32000, 64000]` 和 `min_compression=[3.5, 4.0]` 对应两档预算：`(32000, 3.5)` 和 `(64000, 4.0)`。详见[算法原理 §3](algorithm.md#3-grow-and-prune)。

#### 其他训练参数

| 参数 | 默认值 | 说明 |
| :--- | :--- | :--- |
| `max_piece_length` | `36` | 候选词片的最大字节数。取正整数，或用 `'inf'` 取消长度限制。 |
| `isolate_digits` | `0` | `0` 表示不单独处理数字。正整数 `k` 将 ASCII 数字 `0`–`9` 与其他内容分开，每个数字词片至多 `k` 位。`'inf'` 也将两者分开，但数字词片长度只受 `max_piece_length` 限制。 |
| `ensure_unicode` | `True` | 开启时，最终词表中的每个多字节词片都能单独按 UTF-8 解码。单字节词片仍可表示一个字符的部分字节。 |
| `special_tokens` | `None` | 训练时预留的特殊符号，见下一节。 |
| `workers` | `1` | C++ 工作线程数，上限为 64。非正数表示按逻辑 CPU 数选取，仍受上限约束。高阶评分时，浮点数求和顺序可能影响得分接近的候选词片的排名。 |
| `verbose` | `True` | 每轮 Grow 和每档 Prune 结束时向 `stderr` 报告耗时，耗时较长时约每 30 秒报告一次进度。设为 `False` 可关闭日志。 |

将 `workers` 和 `verbose` 传给 `train()`，其余参数传给 `Trainer()`。每次调用 `train()` 都会重新检查 `max_piece_length`、`isolate_digits`、`order` 和 `cache`。前三项只接受上述范围内的整数或字符串 `'inf'`，`cache` 只接受布尔值 `True` 或 `False`。值无效时抛出 `ValueError`。

**数字分块与留一评分。** 分块决定训练边界，词片长度限制决定块内可以学到哪些词片。以 `abc12345def` 为例，`isolate_digits=1` 分成 `abc / 1 / 2 / 3 / 4 / 5 / def`，`2` 和 `'inf'` 都分成 `abc / 12345 / def`。设为 `2` 时，训练器在 `12345` 内学习切分位置，每个词片最多两位。文档级留一评分把每个块视为一篇独立文档。

### 2.3 预留特殊符号 ID

若对话模板或中间填充（FIM）需要控制符，可在 `Trainer(special_tokens=...)` 中预留它们的 token ID：

```python
from bytepiece import Trainer, AddedToken

corpus = ['今天天气不错', 'Hello world!']
tokenizer = Trainer(
    max_vocab_size=1000,
    special_tokens=['<|im_start|>', '<|im_end|>', AddedToken('<|endoftext|>', atomic=False)],
).train(corpus, workers=4, verbose=False)

print(tokenizer.special_tokens['<|im_start|>'])  # 3（固定紧接在 <pad>/<bos>/<eos> 之后）
```

训练器先从 `max_vocab_size` 中扣除预留名额，再为普通词片分配 ID。按列表预留时，上例的三个符号依次取得 ID `3`、`4`、`5`。即使一次训练 `[100000, 50000]` 两档，它们的 ID 也相同。若等到词表已有 `100000` 项时再注册这三个新符号，词表就会增至 `100003` 项。

预留只影响名额和 ID 分配。训练时，语料中与符号同名的文本仍按普通文本处理。编码时是否整体匹配，取决于 `atomic`（见[第 4 节](#4-特殊符号与注册词)）。

### 2.4 选择剪枝阶数与训练预算

默认的 `order=1` 根据词片在各篇文档中的频数评分。若要考虑上下文，可用 `pip install -U "bytepiece[high-order]"` 安装 `any-gram>=0.2.0`，或在源码目录运行 `pip install ".[high-order]"`。Linux、Windows 和 macOS 上，安装匹配的 any-gram 预编译包即可使用；从源码构建需要 C++17 编译器。

高阶剪枝时，有限阶基座最多参考前 $`n-1`$ 个 token；`order='inf'` 使用无穷阶基座，考虑所有匹配的上下文后缀。文档级留一评分从基座的统计量中扣除当前文档。默认的 `cache=True` 还利用本篇已读前缀中的词频和后缀匹配结果。文档前缀缓存在每次预测后更新，换篇时清空。设为 `cache=False` 时，只用基座评分。

若 any-gram 拟合或评分失败，`train()` 会抛出 `RuntimeError`，指出失败发生在生长探测还是剪枝阶段。`verbose=False` 只关闭进度输出。

下面前两次训练固定词表上限，分别启用和关闭缓存；第三次只设 B/Tok 下限，由训练器决定词表大小：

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

- **Grow（生长）**：三种配置都按一阶合并收益选择相邻词片。指定 `max_vocab_size` 时，词表上限决定何时转入剪枝。只设 `min_compression` 时，达到目标 B/Tok 后，训练器逐轮比较指定阶数的基座留一代价，据此确定何时停止生长。
- **Prune（剪枝）**：估计拆分各候选词片后预测代价和 token 数的变化，再按预算选择要删除的词片。`cache` 只控制高阶删词评分（至多两轮），与重读语料用的缓存相互独立。

三次训练都返回标准的 `Tokenizer`。`.bpk` 保存最终的 Unigram 词表，分词、采样和解码只需 BytePiece。

**高阶剪枝时怎样选 `cache`？** 如果希望缩短 token 序列，可先试默认的 `cache=True`；如果目标是降低无缓存基座的 BPB，可先试 `cache=False`。剪枝和评测的缓存开关彼此独立。比较两份词表时，固定留出集、评测阶数和评测时的缓存设置，见[高阶剪枝对照](benchmarks.md#21-高阶语言模型剪枝)。用于下游模型时，可在相同训练预算下比较两份词表的效果。

### 2.5 导入外部词频表

已有 `{词片: 频数}` 字典时，可以直接构建 `Tokenizer`。键为 `str` 或 `bytes`，值为正有限数。`str` 键直接编码为 UTF-8，字节相同的键会合并计数。

若频数均为正整数，可设 `drop_dead=True`。分词器会补齐全部 256 个单字节词片，去掉频数为 1 的多字节词片，再用 Viterbi 反复切分各词条，剔除未被选中的词片，并将其频数分配给切分所得的子词片：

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

## 3. 分词与批处理（`Tokenizer`）

### 3.1 词片、ID 与文本

`Tokenizer()` 默认在 3 个内置符号之外提供全部 256 个单字节词片。传入字典时，默认只使用给定的普通词片；因此 `Tokenizer({})` 只有 3 个内置符号。若词表无法覆盖输入，编码会抛出 `ValueError`。

`tokenize()` 返回词片序列，`encode()` 返回对应的 token ID 列表。`iter=True` 返回已编码结果的迭代器。下面用同一段文本核对两种表示：

```python
from bytepiece import Tokenizer

tok = Tokenizer()  # 不传参数时得到一个包含全部 256 单字节的分词器
text = '今天天气不错'

pieces = tok.tokenize(text)  # 普通词片为 bytes，注册符号为 str
ids = tok.encode(text)               # list[int]
ids_iter = tok.encode(text, iter=True)  # 已编码 ID 的迭代器
assert tok.decode(ids) == text

first_id = tok.piece_to_id(pieces[0])
assert first_id == ids[0]
assert tok.id_to_piece(first_id) == pieces[0]
assert tok.pieces_to_ids(pieces) == ids
assert tok.ids_to_pieces(ids) == pieces
print(tok.piece_score(pieces[0]))    # 该词片的对数概率 log(p)
```

- **编码输入**：`str` 先做 NFC 归一化，再转为 UTF-8；`bytes` 保持原样。匹配到的原子符号划定切分边界，两侧的普通文本分别分词。空格和换行本身不划分边界。
- **词片查询**：普通词片用 `bytes` 表示，内置和注册符号用 `str` 表示。`piece_to_id()` 按这个类型区分两者。`piece_score()` 和 `piece_count()` 只接受普通词片，分别返回对数概率和原始频数。
- **解码输出**：`decode()` 默认跳过特殊符号，拼接剩余字节，再按 UTF-8 解码为 `str`。普通字符串往返后得到 NFC 形式。无效字节默认被忽略（`errors='ignore'`）。要保留任意原始字节，可用 `pieces = tok.tokenize(data, split_special_tokens=True)` 分词，再用 `b''.join(pieces)` 拼接词片。

### 3.2 确定性分词与随机采样（`alpha`）

`alpha` 为负时使用确定性 Viterbi 分词，非负时作为采样的逆温度。设 $`S(w)`$ 为切分路径 $`w`$ 上各词片的对数概率之和，采到该路径的概率正比于 $`\exp(\alpha S(w))`$。

| `alpha` | 行为 |
| :--- | :--- |
| 负数（默认 `-1`） | 确定性地选出一条得分最高的路径。 |
| `0` | 在所有合法切分中均匀采样。 |
| 正数 | 按路径得分采样。值越大，概率越集中在高分路径上。 |

`alpha` 必须是有限数。传入 `NaN` 或 `±inf` 会抛出 `ValueError`。要复现一次采样，在相同输入和参数下用 `set_seed()` 重置随机种子：

```python
from bytepiece import Tokenizer

tok = Tokenizer({b'ab': 10, b'bc': 10, **{bytes([i]): 1 for i in range(256)}})
tok.set_seed(42)
a = tok.encode('abcabc', alpha=0.5)
tok.set_seed(42)
b = tok.encode('abcabc', alpha=0.5)
assert a == b  # 相同种子结果可复现
```

### 3.3 多线程批处理与零拷贝输出

`encode_batch()` 为每条输入返回 token ID 列表，`tokenize_batch()` 返回词片列表，两者都保留输入顺序。若下游使用 NumPy，可调用 `encode_batch_flat()`，直接从输出缓冲区创建两个数组视图：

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

`flat_ids` 是拼接后的 token ID 数组（`int32`）。`offsets`（`int64`）记录每条输入在这个数组中的起点，末项为 token 总数。第 `i` 条输入对应 `flat_ids[offsets[i]:offsets[i+1]]`。这里的偏移按 token 计数，原文中的字符或字节区间见[第 5 节](#5-下游训练管线)。

`num_threads <= 0`（默认 `-1`）时，线程数上限由 CPU 核心数决定。实际线程数还受批次条数和总字节数限制。采样时，分词器根据批次内下标为每条输入派生随机种子；固定种子和输入顺序后，改变线程数不影响结果。

## 4. 特殊符号与注册词

### 4.1 内置符号与两个独立属性

BytePiece 固定保留 `0=<pad>`、`1=<bos>`、`2=<eos>`。默认编码既不插入这些符号，也不匹配它们的字面量。需要起止标记时，传入 `add_bos=True`、`add_eos=True` 或使用模板。批量填充默认使用 `<pad>`。

对额外注册的符号，`atomic` 和 `special` 分别控制匹配与解码：

- **`atomic=True`**：编码时将 `content` 的 UTF-8 字节串作为整体匹配。若同一起点有多个允许匹配的符号，取最长的一个。
- **`special=True`**：将符号列入 `special_tokens` 和 `all_special_ids`。`decode()` 默认跳过它，传入 `skip_special_tokens=False` 可保留它的字面量。

| `atomic` | `special` | 整体匹配 | 默认解码 | 用途 |
| :--- | :--- | :--- | :--- | :--- |
| `True` | `True` | 是 | 跳过 | 文本中可识别的控制符 |
| `True` | `False` | 是 | 保留 | 需要整体保留的名称或短语 |
| `False` | `True` | 否 | 跳过 | 仅按 ID 插入的控制符 |
| `False` | `False` | 否 | 保留 | 仅按 ID 插入、解码时保留的符号 |

例如，若结束标记只应由模板插入，可将它注册为 `atomic=False, special=True`。用户输入同名文本时，分词器按普通词片切分，不会产生这个控制符的 ID。下例对比三种注册方式：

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

### 4.2 新增与修改规则

- **选择属性**：对字符串，`add_special_tokens()` 默认为 `atomic=True, special=True`，`add_tokens()` 默认为 `atomic=True, special=False`。对 `AddedToken`，以对象自身的属性为准。`single_word` 和 `normalized` 仅用于兼容 Hugging Face 的构造参数，不改变字节匹配规则。
- **分配 ID**：传入单个 `str`、`AddedToken` 或列表时，从当前 `vocab_size` 起依次分配空闲 ID，跳过已注册的同名符号。用 `{'<|sp|>': 1000}` 这样的字典可指定 ID，并覆盖同名符号的 ID 和属性。
- **处理空白**：`AddedToken('<|sp|>', lstrip=True, rstrip=True)` 分别移除匹配符号左侧和右侧紧邻的 ASCII 空白。移除的空白不计入符号的偏移区间，解码时也不会恢复。
- **检查冲突**：符号名须非空，ID 须非负且不能与普通词片或其他符号共用。内置 ID `0`、`1`、`2` 仅供对应的内置符号使用。违反这些规则会触发 `ValueError`，并保留原有注册信息。

### 4.3 允许、禁止与按普通文本处理

以下选项作用于所有 `atomic=True` 的注册符号，包括 `special=False` 的符号。要把字面量当作普通文本，使用 `split_special_tokens=True`；要选择性识别符号，使用 `allowed_special`；要在匹配时拒绝输入，使用 `disallowed_special`。在同一起点，禁用规则优先。

异常会指出符号名和从 0 开始的字节偏移，批处理时还会给出批次内下标。对 `str`，偏移按 NFC 归一化后的 UTF-8 字节计算；对 `bytes`，按原始字节计算。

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

# 3. 命中 <b> 时，异常会指出符号名和字节偏移。批量编码还会报告批次内下标。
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

### 4.4 不同分词器的默认行为

| 库 | 文本中出现已注册符号时 | 原子匹配开关 | 默认解码 |
| :--- | :--- | :--- | :--- |
| BytePiece | 整体匹配 `atomic=True` 的符号 | `split_special_tokens=True` 关闭匹配 | 跳过特殊符号 |
| tiktoken | 遇到特殊符号时抛出异常 | `encode_ordinary()` 按普通文本编码 | 保留字面量 |
| Hugging Face `tokenizers` | 整体匹配已注册符号 | `add_special_tokens=False` 只关闭后处理阶段的插入 | 跳过特殊符号 |
| SentencePiece | 匹配 `USER_DEFINED`，不匹配 `CONTROL` | 无运行时开关 | 跳过 `CONTROL`，保留 `USER_DEFINED` |

## 5. 下游训练管线

### 5.1 双句模板（`TemplateProcessor`）

`single` 和 `pair` 分别指定单句和双句的拼接顺序。`$A`（或 `$0`）代表第一句，`$B`（或 `$1`）代表第二句。序列或特殊符号的类型 ID 默认为 `0`，加上 `:1` 可改为 `1`。下例将第二句和末尾的 `<eos>` 标为 `1`，用 `return_token_type_ids=True` 同时取回 token ID 和类型 ID：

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

### 5.2 截断、填充、偏移量与张量

将文本列表传给 `tokenizer(...)`，默认返回包含 `input_ids` 和 `attention_mask` 的字典。下例将每行截断或填充到 16 个 token，并用 `return_offsets=True` 取回每个 token 的原文区间。`return_tensors='np'` 返回 NumPy 数组，`'pt'` 返回 PyTorch 张量：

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

**读懂偏移。** `offset_mapping` 与 `input_ids` 逐项对应，区间从 0 开始，包含起点、不含终点。模板插入的符号、额外添加的起止标记和填充位置都用 `(0, 0)` 表示。

| 输入 | `offset_type='char'`（默认） | `offset_type='byte'` |
| :--- | :--- | :--- |
| `str` | 原字符串中的字符区间 | NFC 归一化后的 UTF-8 字节区间 |
| `bytes` | 原始字节区间 | 原始字节区间 |

上例的 `Tokenizer()` 将 `你` 的 3 个 UTF-8 字节分别编码。它们的字符区间都是 `(0, 1)`，字节区间依次为 `(0, 1)`、`(1, 2)`、`(2, 3)`。其他 `offset_type` 值会触发 `ValueError`。若 NFC 将多个字符合成一个，字符区间覆盖它们在原文中的整个范围。组合标记重排时，共享同一对齐区间的字符会得到相同偏移。

需要偏移或回答掩码时，请使用 `TemplateProcessor` 或省略后处理器。自定义函数只返回 ID，无法指明每个 ID 的来源；此时请求偏移会触发 `ValueError`。自定义函数先处理完整序列，再按 `max_length` 截断。

**控制序列长度。**

- **截断**：传入 `max_length` 默认启用截断。`truncation=True` 要求提供 `max_length`；`truncation=False` 关闭截断，此时仍可用 `max_length` 指定填充目标。
- **方向与标记**：`max_length` 包含 `add_bos`、`add_eos` 和 `TemplateProcessor` 插入的标记。单句不启用滑窗时，默认右截断（`truncation_side='right'`）先为标记留位，再截短正文。若标记数已超出上限，则取完整序列的前 `max_length` 个 token。左截断（`'left'`）始终取末尾 `max_length` 个 token。
- **滑动窗口**：传入 `return_overflowing_tokens=True, stride=4` 时，相邻窗口重叠 4 个 token，要求 `0 <= stride < max_length`。右截断从完整序列的首窗向右移动，左截断从末窗向左移动。起始窗口为主序列，其余窗口的 ID 列表放入 `overflowing_tokens`。
- **填充与掩码**：`padding_side` 选择左填充或右填充，`pad_token_id` 默认为 `0`，`bos_token_id` 和 `eos_token_id` 固定为 `1` 和 `2`。`attention_mask` 中实际 token 为 `1`，填充位置为 `0`。不填充时各行可不等长，空序列的掩码为 `[]`。张量要求各行等长。

### 5.3 中间填充（FIM）

`encode_fim()` 接收前缀、后缀和可选的中间文本，按 `FIMProcessor` 指定的格式插入标记后编码。下例使用 `psm` 格式，并在解码时保留标记以查看各段的顺序：

```python
from bytepiece import Tokenizer, FIMProcessor

tok = Tokenizer()
fim = FIMProcessor(format='psm').register(tok)  # 也支持 format='spm'
ids = tok.encode_fim('def add(a, b):\n    ', 'return c', middle='a + b\n', fim_processor=fim)
print(tok.decode(ids, skip_special_tokens=False))
```

> 省略 `fim_processor` 时，`encode_fim()` 使用默认的 `FIMProcessor()`，并在当前分词器中注册 `<|fim_prefix|>`、`<|fim_suffix|>` 和 `<|fim_middle|>`。若三个符号此前都未注册，首次调用会使 `vocab_size` 增加 3。

### 5.4 对话模板与 SFT 回答掩码（`apply_chat_template`）

`apply_chat_template()` 用 Jinja2 模板（`pip install jinja2`）或 Python 函数将消息列表渲染成文本。默认返回编码后的 token ID，传入 `tokenize=False` 可直接查看渲染结果。

监督微调（SFT）时，可用 `assistant_masks` 选出参与损失计算的回答 token。请求掩码需要 Jinja2 模板：用 `{% generation %}...{% endgeneration %}` 标记回答区间，编码时传入 `return_assistant_tokens_mask=True`。掩码与 `input_ids` 逐项对应，与非空回答区间重叠的 token 标为 `1`，其余为 `0`。同时传入 `return_offsets=True` 可取回 `offset_mapping`。选择字符或字节偏移得到相同的掩码。下例也将回答末尾的 `<|im_end|>` 和换行标为 `1`：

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

# 当前对话还没有回答，模板中标记的回答区间为空，掩码全为 0。
prompt_out = tok.apply_chat_template(messages[:1], add_generation_prompt=True,
                                     return_assistant_tokens_mask=True)
assert sum(prompt_out['assistant_masks']) == 0
```

### 5.5 流式增量解码

生成文本时，一个字符的 UTF-8 字节可能分散在多个 token 中。将逐个生成的 token ID 传给 `decode_stream()`，内部的 `IncrementalDecoder` 会暂存末尾不完整的字节序列，收齐后再输出字符。若生成结束时仍有残缺字节，流式解码默认按 `errors='replace'` 处理：

```python
from bytepiece import Tokenizer

tok = Tokenizer()
ids = tok.encode('你好世界')
chunks = list(tok.decode_stream(ids))
assert ''.join(chunks) == '你好世界'
```

## 6. 保存、加载与导出

### 6.1 三种保存方式

| 保存方式 | 保存内容 | 适用场景 |
| :--- | :--- | :--- |
| `save('x.bpk')` | 普通词片、得分、频数、预建前缀树和注册符号 | 单文件部署，默认用 `mmap` 加载 |
| `save('x.json')` | 普通词片、token ID 和频数或概率 | 检查词表，加载时重建前缀树 |
| `save_pretrained()` | `bytepiece.bpk` 和 `tokenizer_config.json`，含 `TemplateProcessor` 配置和字符串对话模板 | 分发模型目录，可用 `save_hf=True` 另存 Hugging Face 的 `tokenizer.json` |

下例先保存并重新加载普通词表，再注册符号、配置模板，最后用 `from_pretrained()` 从目录恢复分词器。示例中的 `save_hf=True` 使用 `tokenizers` 0.x 的 `ByteLevel` 预分词器，请安装 `tokenizers<1`。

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
    del loaded

# 支持 pickle，可直接传给多进程 DataLoader / spawn 子进程
cloned = pickle.loads(pickle.dumps(tok))
assert cloned.encode('你好') == tok.encode('你好')
```

**映射与内存。** `Tokenizer('x.bpk')` 默认以只读方式映射文件，多个进程可共享物理页。用 `Tokenizer('x.bpk', mmap=False)` 可将文件读入普通内存。`from_pretrained()` 也会映射目录中的 `bytepiece.bpk`。在要求先关闭映射才能删除文件的文件系统上，应像上例一样，在退出临时目录前释放分词器。若向 `Tokenizer.from_bytes()` 传入自己的 `mmap` 对象，关闭映射前须先释放所有引用它的分词器。

**频数与得分。** `.bpk` 和 BytePiece JSON 都保留训练得到的原始整数频数，可用 `piece_count()` 查询。JSON 每行一个词条，以词片字节的 Base64 编码为键，值依次为 token ID、可读文本和频数。加载时由频数重建对数得分。使用浮点权重或加载缺少频数的旧模型时，第三项改存归一化概率 $`p_w`$。

**注册符号与模板。** BytePiece JSON 只保存普通词片。要保留注册符号，用 `.bpk`；要同时保留模板配置，用 `save_pretrained()`。若对话模板是 Python 函数，从目录或 `pickle` 恢复分词器后需重新设置该函数。

### 6.2 导出到 Hugging Face 和 SentencePiece

`to_hf_tokenizer()` 和 `to_transformers()` 返回分词器对象，`convert_to_hf()` 和 `convert_to_sentencepiece()` 写入模型文件。两种目标格式处理注册符号的规则不同。若下游依赖特定的 token ID 或切分边界，请用实际输入核对导出结果。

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

**Hugging Face。** 普通词片通过 GPT-2 的字节到 Unicode 映射写入 Unigram 词表。普通文本先经 NFC 归一化，再经 `ByteLevel` 处理。正则预切分已关闭，换行按普通字节处理。注册符号转为 `AddedToken`，保留 `special`、`lstrip` 和 `rstrip`。目标格式没有独立的 `atomic` 开关，原来只按 ID 插入的符号也可能匹配输入中的字面量。

**SentencePiece。** 注册符号的类型只取决于 `atomic`，与 `special` 无关。`atomic=True` 映射为 `USER_DEFINED`，解码时保留；`atomic=False` 映射为 `CONTROL`，解码时跳过。另有三处差异：

- **文本处理**：模型使用 `identity` 归一化器，若需与 BytePiece 的 `str` 输入一致，请先做 NFC 归一化。`split_by_whitespace=False` 允许词片跨空格。空格在词表中写成 `▁`，输入中的字面量 `▁` 也会解码为空格。
- **字节回退**：导出器启用 `byte_fallback`，在词表末尾追加全部 256 个 `<0xXX>` 字节词片。回退时使用这些新 ID。SentencePiece 处理非法 UTF-8 输入时会用 `U+FFFD` 替换无效字节。
- **ID 与命名**：ID `0`、`1`、`2` 分别对应 `<unk>`、`<s>`、`</s>`。普通词片若无法按 UTF-8 解码、含空字节或转换后重名，原 ID 处会写入 `<unused_i>` 一类的占位符，以保留后续词片的 ID。注册符号若与已有名称或 `<unk>`、`<s>`、`</s>`、`<0xXX>` 等保留名冲突，导出会抛出 `ValueError`。

## 7. 接口速查

| 名称 | 作用 |
| :--- | :--- |
| `Trainer(...)` / `train()` | 训练词表，返回 `Tokenizer` 或按预算顺序排列的 `list[Tokenizer]` |
| `Tokenizer(pieces, drop_dead=...)` / `from_bytes()` / `load_mmap()` / `from_pretrained()` | 从词频字典、模型文件、二进制缓冲区或模型目录构建分词器 |
| `save()` / `to_bytes()` / `save_pretrained()` | 保存模型文件、获取二进制数据或写入模型目录 |
| `encode()` / `encode_pair()` / `encode_batch()` / `encode_batch_flat()` | 将单条、双句或批量输入编码为 token ID，批量结果可用 NumPy 数组表示 |
| `tokenize()` / `tokenize_batch()` | 返回词片序列，普通词片为 `bytes`，注册符号为 `str` |
| `set_seed()` | 设置随机分词的种子 |
| `decode()` / `decode_batch()` / `stream_decoder()` / `decode_stream()` | 将 token ID 解码为文本，支持单条、批量和流式解码 |
| `piece_to_id()` / `id_to_piece()` / `pieces_to_ids()` / `ids_to_pieces()` | 在词片与 token ID 之间转换 |
| `piece_score()` / `piece_count()` | 查询普通词片的对数概率或原始频数，无频数记录时 `piece_count()` 返回 `0` |
| `add_special_tokens()` / `add_tokens()` / `get_special_tokens()` / `get_added_tokens()` | 注册符号，查询其中的特殊符号或全部注册符号 |
| `special_tokens` / `all_special_ids` / `is_special_token_id()` / `vocab_size` | 查询含内置符号的特殊符号表、判断 ID 是否为特殊符号、查看词表大小 |
| `AddedToken` / `TemplateProcessor` / `FIMProcessor` | 定义符号属性、单句和双句模板或 FIM 格式 |
| `encode_fim()` / `apply_chat_template()` | 编码 FIM 输入，渲染对话并按需返回 `assistant_masks` |
| `to_hf_tokenizer()` / `to_transformers()` / `convert_to_hf()` / `convert_to_sentencepiece()` | 创建 Hugging Face 分词器对象，或导出 Hugging Face 和 SentencePiece 模型文件 |
