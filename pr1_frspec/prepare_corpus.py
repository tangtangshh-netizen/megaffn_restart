#!/usr/bin/env python3
"""Prepare FR-Spec training corpus and held-out 100-prompt validation set.

Outputs under tp1_opti/pr1_frspec/corpus/:
  - corpus_train.txt          (mixed Chinese / English / code / GSM8K-PC90 train split)
  - real_diverse_100.jsonl    (30 zh QA + 30 code gen + 40 held-out GSM8K prompts)
  - split_summary.json        (provenance counts, no validation leakage)
"""
import json
import re
from pathlib import Path

REPO = Path("/home/s00910136/megaffn_opti")
OUT = REPO / "tp1_opti/pr1_frspec/corpus"
OUT.mkdir(parents=True, exist_ok=True)


def extract_gsm8k_questions():
    """Extract unique GSM8K question strings from prepared PC90 prompts."""
    qs = set()
    patterns = [
        "diag_tp1_20261216/run_work/b1_64k_30/prefix_cache_*/result/*.full.jsonl",
        "diag_tp1_20261216/run_work/b1_128k_30/prefix_cache_*/result/*.full.jsonl",
    ]
    for pat in patterns:
        files = sorted(REPO.glob(pat))
        if not files:
            continue
        with open(files[-1], encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                q = row.get("question", "")
                for part in re.split(r'(?<=[?])\s+(?=[A-Z0-9"\'])', q):
                    part = " ".join(part.split())  # normalize whitespace
                    if len(part) >= 80 and part.endswith("?"):
                        qs.add(part)
    return sorted(qs, key=lambda x: (len(x), x))


ZH_QA_30 = [
    ("请解释为什么在长上下文推理中前缀缓存（prefix caching）能够显著降低 TTFT。",
     "前缀缓存会复用已计算请求的 KV cache 与线性注意力状态。对于共享前缀的请求，只需要对未命中的后缀 token 进行预填充，因此预填充的 token 数量和注意力计算量都大幅减少，首 token 延迟 TTFT 明显下降。"),
    ("什么是投机解码（speculative decoding）？它为什么不会改变模型的输出分布？",
     "投机解码使用一个较小的草稿模型或 MTP 头一次提出多个候选 token，再由目标模型对这些候选进行并行验证，并用拒绝采样保证最终接受的 token 服从目标模型的真实分布。因此在不改变目标模型分布的前提下可以提升吞吐并降低 TPOT。"),
    ("在多卡部署中，数据并行（DP）和纯张量并行（TP）相比有什么优点？",
     "数据并行把不同请求分配到不同卡上，每张卡保存完整权重与 KV cache，不需要在推理步内做跨卡张量通信，仅在调度或统计阶段协调，因此对延迟更友好；但在单请求较长时显存占用更高，负载均衡也更依赖路由策略。"),
    ("请简述 Gated DeltaNet（GDN）相比标准注意力机制的显存与计算特点。",
     "GDN 是线性注意力变体，维护固定大小的循环状态而不是与序列长度线性增长的 KV cache，推理时状态大小与序列长度无关。它适合长上下文，但在并行预填充时需要进行分块（chunk）计算和状态传递。"),
    ("为什么在 Ascend 上做算子级 profiling 时要区分 AIC 和 AIV 核的利用率？",
     "Ascend AI Core 由负责矩阵计算的 AIC 和负责向量计算的 AIV 组成，不同算子的瓶颈可能完全不同。分别观察 AIC 的 Cube/MAC 利用率和 AIV 的向量/搬运利用率，才能判断是算力受限、MTE2 带宽受限还是向量调度空转。"),
    ("请解释 KV cache 使用 mxfp8 量化后对带宽和精度的主要影响。",
     "mxfp8 使用 FP8 E4M3 存储 KV 并配合动态 microscaling 缩放，可将 KV cache 的显存占用和读取带宽降低约一半，从而缓解长上下文 decode 阶段的带宽压力；代价是引入量化误差，需要用精度与接受率测试确认其影响可接受。"),
    ("什么是前缀感知（prefix-aware）路由？它适用于什么场景？",
     "前缀感知路由是根据请求开头若干 token 的哈希或特征，把具有相同或相似前缀的请求尽量路由到同一副本，从而最大化该副本的前缀缓存命中率。它适用于多副本同构部署且请求之间存在大量共享系统提示或长公共前缀的场景。"),
    ("请说明 TPOT、ITL 和 TTFT 三个指标的差别。",
     "TTFT 是首 token 延迟，主要反映排队与预填充时间；ITL 是相邻输出 token（或投机步）之间的间隔；TPOT 是总生成时间除以输出 token 数，反映长期平均每个输出 token 的耗时。在开启 MTP 时 ITL 通常大于 TPOT，因为一个投机步可能产生多个被接受的 token。"),
    ("为什么长上下文场景下 decode 阶段的耗时往往由权重读取带宽决定？",
     "在小批量 decode 时，矩阵乘的算术强度较低，每生成一个 token 都需要读取大量模型权重，计算单元无法完全掩盖访存。此时实际耗时接近权重字节数除以 HBM 有效带宽，因此提升是有限带宽下的物理问题。"),
    ("请解释前缀缓存块大小（block size）对命中率与显存碎片的影响。",
     "块大小越大，前缀匹配的粒度越粗，尾部未对齐部分无法复用，命中率可能下降；块大小越小，匹配更精细但元数据与哈希开销增加。对于混合 Mamba/GDN 模型还需要与状态检查点对齐，常常需要折中。"),
    ("什么是 ACL Graph / CUDA Graph 捕获？它主要优化哪部分开销？",
     "把一段固定的推理计算图预先录制下来，在每次执行时直接回放，从而减少 Python 调度、算子下发和主机与设备同步次数。它主要压缩 host gap 和发射开销，对长序列中 kernel 本身的计算时间影响较小。"),
    ("请说明为什么在编写 Triton 内核时把常量加载移到循环外可以提升性能。",
     "循环外加载一次可以避免每次迭代重复进行全局内存访问和指令发射，减少访存次数和寄存器压力，同时让编译器更容易复用向量寄存器，尤其在小 batch 且循环次数多的场景下收益明显。"),
    ("请解释为什么投机解码中草稿模型的词表裁剪（FR-Spec）需要保留目标模型的验证。",
     "草稿模型只在子词表上做 argmax 或采样，以降低 lm_head 的权重读取和采样开销；但最终 token 仍由目标模型全词表 logits 验证。若目标 token 不在子词表内，该草稿 token 会被拒绝并由目标模型重新给出，因此输出分布保持不变。"),
    ("请简述为什么在 CPU 上使用 fastokens 等快速 tokenizer 后端可以减少主机开销。",
     "分词与流式解码在 CPU 上执行，长提示或高频流式响应时可能成为主机瓶颈。fastokens 等实现通过更高效的 Rust 实现替换默认 tokenizer 和 DecodeStream，减少 Python 层和字符串处理开销，从而降低端到端延迟抖动。"),
    ("为什么在对称 8 卡机器上仍然建议固定同一张卡并记录卡号？",
     "虽然硬件规格对称，但共享机器上其他容器可能占用部分卡或导致温度、频率和带宽波动。固定卡并记录空闲检查可以避免残留进程导致的 OOM 与测量噪声，也便于复现和问题定位。"),
    ("请解释什么是 MoE 模型中的专家并行（EP），并说明它与其推理延迟的关系。",
     "专家并行把不同专家分布到不同设备上，每个 token 需要经过路由并通过 all-to-all 通信送到对应专家计算再聚合。它节省单卡权重显存，但引入通信开销与负载均衡问题，低并发时可能显著增加延迟。"),
    ("为什么将 MTP 的投机步数从 3 增加到 5 可以降低 TPOT，但 ITL 可能上升？",
     "增加投机步数后单步草稿模型运行次数和每步可接受的 token 数都增加，平均每 token 耗时（TPOT）通常下降；但每一步验证和草稿计算本身更长，因此步间间隔 ITL 会变大。需要结合接受率评估净收益。"),
    ("请说明为什么在某些算子后需要保留 padding 行清零，而不能简单使用 torch.empty。",
     "下游矩阵乘或归约可能读到 padding 行，如果 padding 行包含未初始化内存中的 NaN 或极大值，会通过广播或归约污染有效结果。使用 torch.empty 前应保证所有有效元素会被覆写，并显式将 padding 尾部清零。"),
    ("什么是首 token 延迟的 P99 指标，为什么仅看平均值不够？",
     "P99 表示 99% 请求的首 token 延迟不超过该值，用于刻画尾部体验。平均值可能被大量快请求拉低，而少数长请求、缓存未命中或调度抖动会造成明显卡顿，因此需要同时关注 P90/P99 等尾延迟指标。"),
    ("请简要解释 Adam 优化器中的一阶和二阶动量分别起什么作用。",
     "一阶动量类似于梯度指数滑动平均，帮助加速收敛并抑制噪声；二阶动量估计梯度平方的滑动平均，用于自适应缩放每个参数的学习率，使稀疏梯度参数获得更大的更新幅度。"),
    ("请解释 BPE 分词器中的 merge 顺序对 token id 编号的影响。",
     "BPE 训练时越早学习到的合并对越先被加入词表，通常编号越靠前，对应更常见的基础子词组合。因此低编号 token 往往是高频常用片段，在词表裁剪时可以用编号作为兜底排序参考。"),
    ("为什么在计算 softplus 时需要做数值稳定性处理？",
     "当输入 x 很大时 exp(beta*x) 会溢出，当 x 为负时 1+exp(beta*x) 可能因舍入误差变为 0 导致 log 出现负无穷或 NaN。使用分段阈值或 log1p 等稳定写法可以避免溢出并保持精度。"),
    ("请说明知识蒸馏中温度参数 T 对软标签分布的影响。",
     "温度 T 越高，教师模型输出的 softmax 分布越平滑，类别间相对关系被放大，学生可以学习到更多负类信息；温度越低分布越尖锐，接近硬标签。通常训练时使用较高温度，验证或推理时恢复 T=1。"),
    ("为什么在高性能推理服务中需要限制 max-num-batched-tokens？",
     "该参数决定每一步调度的 token 上限，从而控制单步 prefill 的显存峰值和延迟。过大可能导致激活显存不足或长时间占用设备，过小则会增加空闲时间并降低 prefill 吞吐，需要结合卡显存与延迟目标调优。"),
    ("请解释前缀缓存的哈希链式匹配原理，以及为什么只匹配连续完整块。",
     "每个块的内容哈希会结合前一个块的哈希，形成链式指纹，用于区分不同上下文中的相同 token 片段。只有从头开始连续命中的块才能真正复用 KV，若中间某个块不匹配，后面的块即使内容相同其位置和注意力范围也不同，不能直接复用。"),
    ("什么是在线服务中的 goodput，它与 throughput 有什么区别？",
     "throughput 统计系统总产出的 token 速率，而 goodput 只统计满足时延或质量等 SLO 约束的有效产出。在高并发下 throughput 可能继续上升但大量请求超出延迟目标，goodput 反而下降，因此它是更贴近业务体验的指标。"),
    ("请简述为什么使用数据并行时需要注意各副本的前缀缓存一致性。",
     "数据并行各副本维护独立的 KV 缓存，如果同一长前缀的请求被随机分配到不同副本，每个副本都需要重复预填充一次，消耗额外算力并降低总体吞吐。前缀感知路由可以尽量把同类请求集中到同一副本，提高缓存复用。"),
    ("请说明 Python 中浅拷贝与深拷贝的区别，并举一个常见踩坑场景。",
     "浅拷贝只复制对象的顶层引用，嵌套的可变对象仍共享；深拷贝递归复制所有层级的对象。例如用 list * n 或 copy.copy 创建二维列表时，修改一个子列表会影响其他行，需要显式逐行复制或使用 deepcopy。"),
    ("为什么在性能对比实验中建议使用 ABBA 交错顺序而不是先跑完 A 再跑 B？",
     "机器温度、频率、后台负载和缓存状态会随时间漂移，先 A 后 B 会把这种漂移混入差异。ABBA 交错使两组的测量顺序对称，可抵消线性漂移，并通过多次重复评估噪声水平，使结论更稳健。"),
    ("请简要说明软件规格书中接口契约、非功能需求和回滚方案各自的作用。",
     "接口契约明确输入输出格式、状态与兼容边界，保证各模块可以独立实现与测试；非功能需求约束性能、资源、可靠性和可观测性；回滚方案通过开关或版本回退，在出现线上异常时能够快速恢复服务。"),
]
assert len(ZH_QA_30) == 30

CODE_30 = [
    ("Write a Python function `fibonacci(n)` that returns the n-th Fibonacci number (fib(0)=0, fib(1)=1) iteratively.",
     "def fibonacci(n: int) -> int:\n    if n < 2:\n        return n\n    a, b = 0, 1\n    for _ in range(2, n + 1):\n        a, b = b, a + b\n    return b\n"),
    ("Write a Python function `is_palindrome(s)` that checks whether a string is a palindrome ignoring case and non-alphanumeric characters.",
     "def is_palindrome(s: str) -> bool:\n    t = [c.lower() for c in s if c.isalnum()]\n    return t == t[::-1]\n"),
    ("Write a Python function `merge_sorted(a, b)` that merges two sorted lists into one sorted list.",
     "def merge_sorted(a, b):\n    i = j = 0\n    out = []\n    while i < len(a) and j < len(b):\n        if a[i] <= b[j]:\n            out.append(a[i]); i += 1\n        else:\n            out.append(b[j]); j += 1\n    out.extend(a[i:]); out.extend(b[j:])\n    return out\n"),
    ("Write a Python function `binary_search(arr, target)` returning the index of target in a sorted list or -1 if not found.",
     "def binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        if arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n"),
    ("Write a Python function `word_count(text)` that returns a dictionary mapping each lowercased word to its frequency.",
     "import re\nfrom collections import Counter\n\ndef word_count(text):\n    words = re.findall(r\"[a-zA-Z0-9']+\", text.lower())\n    return dict(Counter(words))\n"),
    ("Write a Python script that reads a JSON Lines file and prints the number of valid JSON objects, skipping malformed lines.",
     "import json, sys\n\ncount = 0\nwith open(sys.argv[1], encoding='utf-8') as f:\n    for line in f:\n        line = line.strip()\n        if not line:\n            continue\n        try:\n            json.loads(line)\n            count += 1\n        except json.JSONDecodeError:\n            pass\nprint(count)\n"),
    ("Write a Python function `flatten(lst)` that flattens an arbitrarily nested list of integers.",
     "def flatten(lst):\n    out = []\n    for x in lst:\n        if isinstance(x, list):\n            out.extend(flatten(x))\n        else:\n            out.append(x)\n    return out\n"),
    ("Write a Python decorator `timer` that prints the execution time of a function in milliseconds.",
     "import time\nfrom functools import wraps\n\ndef timer(fn):\n    @wraps(fn)\n    def wrapper(*args, **kwargs):\n        t0 = time.perf_counter()\n        res = fn(*args, **kwargs)\n        print(f\"{fn.__name__}: {(time.perf_counter()-t0)*1000:.3f} ms\")\n        return res\n    return wrapper\n"),
    ("Write a Python function `group_by_key(items, key_fn)` that groups items into a dict of lists using key_fn.",
     "from collections import defaultdict\n\ndef group_by_key(items, key_fn):\n    out = defaultdict(list)\n    for item in items:\n        out[key_fn(item)].append(item)\n    return dict(out)\n"),
    ("Write a Python function `longest_common_prefix(strs)` that returns the longest common prefix of a list of strings.",
     "def longest_common_prefix(strs):\n    if not strs:\n        return \"\"\n    s = min(strs, key=len)\n    for i, c in enumerate(s):\n        for w in strs:\n            if w[i] != c:\n                return s[:i]\n    return s\n"),
    ("Write a Python function `top_k_frequent(nums, k)` returning the k most frequent elements using a heap.",
     "import heapq\nfrom collections import Counter\n\ndef top_k_frequent(nums, k):\n    cnt = Counter(nums)\n    return [x for x, _ in heapq.nlargest(k, cnt.items(), key=lambda kv: kv[1])]\n"),
    ("Write a bash script that checks whether a given directory exists and prints the total size of files larger than 10 MB inside it.",
     "#!/usr/bin/env bash\nset -euo pipefail\nDIR=\"${1:?usage: $0 DIR}\"\nif [ ! -d \"$DIR\" ]; then\n  echo \"not a directory: $DIR\" >&2\n  exit 1\nfi\nfind \"$DIR\" -type f -size +10M -printf '%s %p\\n' | awk '{sum+=$1} END {printf \"%.2f MB\\n\", sum/1048576}'\n"),
    ("Write a Python function `retry(fn, times=3, delay=0.5)` that retries calling fn on exception and re-raises the last error.",
     "import time\n\ndef retry(fn, times=3, delay=0.5):\n    last = None\n    for attempt in range(times):\n        try:\n            return fn()\n        except Exception as exc:\n            last = exc\n            if attempt + 1 < times:\n                time.sleep(delay)\n    raise last\n"),
    ("Write a Python function `normalize(vec)` that returns a unit vector, handling zero vectors safely.",
     "import math\n\ndef normalize(vec):\n    norm = math.sqrt(sum(x * x for x in vec))\n    if norm == 0.0:\n        return [0.0 for _ in vec]\n    return [x / norm for x in vec]\n"),
    ("Write a Python function `sliding_window_max(nums, k)` returning the maximum of every contiguous window of size k in O(n).",
     "from collections import deque\n\ndef sliding_window_max(nums, k):\n    dq = deque()\n    out = []\n    for i, x in enumerate(nums):\n        while dq and nums[dq[-1]] <= x:\n            dq.pop()\n        dq.append(i)\n        if dq[0] <= i - k:\n            dq.popleft()\n        if i >= k - 1:\n            out.append(nums[dq[0]])\n    return out\n"),
    ("Write a C++ function `reverse_list` that reverses a singly linked list and returns the new head.",
     "struct Node { int val; Node* next; };\nNode* reverse_list(Node* head) {\n    Node* prev = nullptr;\n    while (head) {\n        Node* nxt = head->next;\n        head->next = prev;\n        prev = head;\n        head = nxt;\n    }\n    return prev;\n}\n"),
    ("Write a Python function `parse_query_string(qs)` that parses 'a=1&b=two' into a dict.",
     "from urllib.parse import parse_qs, unquote_plus\n\ndef parse_query_string(qs):\n    parsed = parse_qs(qs, keep_blank_values=True)\n    return {unquote_plus(k): (v[0] if len(v) == 1 else v) for k, v in parsed.items()}\n"),
    ("Write a Python function `chunked(iterable, size)` that yields lists of at most `size` elements.",
     "def chunked(iterable, size):\n    if size <= 0:\n        raise ValueError('size must be positive')\n    buf = []\n    for item in iterable:\n        buf.append(item)\n        if len(buf) == size:\n            yield buf\n            buf = []\n    if buf:\n        yield buf\n"),
    ("Write a SQL query that returns the top 3 departments by total salary from table employees(id, name, dept, salary).",
     "SELECT dept, SUM(salary) AS total_salary\nFROM employees\nGROUP BY dept\nORDER BY total_salary DESC\nLIMIT 3;\n"),
    ("Write a Python function `read_last_lines(path, n)` that streams a text file and returns the last n lines efficiently.",
     "from collections import deque\n\ndef read_last_lines(path, n):\n    with open(path, encoding='utf-8', errors='replace') as f:\n        return list(deque(f, maxlen=n))\n"),
    ("Write a Python script using argparse that accepts --input and --output paths and copies the input file to output.",
     "import argparse, shutil\n\ndef main():\n    p = argparse.ArgumentParser()\n    p.add_argument('--input', required=True)\n    p.add_argument('--output', required=True)\n    args = p.parse_args()\n    shutil.copyfile(args.input, args.output)\n\nif __name__ == '__main__':\n    main()\n"),
    ("Write a Python function `lru_cache_demo` implementing a simple LRU cache of capacity k with get and put.",
     "from collections import OrderedDict\n\nclass LRUCache:\n    def __init__(self, k):\n        self.k = k\n        self.d = OrderedDict()\n    def get(self, key):\n        if key not in self.d:\n            return -1\n        self.d.move_to_end(key)\n        return self.d[key]\n    def put(self, key, value):\n        self.d[key] = value\n        self.d.move_to_end(key)\n        if len(self.d) > self.k:\n            self.d.popitem(last=False)\n"),
    ("Write a Python function `validate_email(email)` using regular expressions that returns a boolean.",
     "import re\n\n_EMAIL_RE = re.compile(r'^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\\.[A-Za-z]{2,}$')\n\ndef validate_email(email: str) -> bool:\n    return bool(_EMAIL_RE.match(email or ''))\n"),
    ("Write a Python function `moving_average(xs, window)` that returns the moving average list with length len(xs)-window+1.",
     "def moving_average(xs, window):\n    if window <= 0 or len(xs) < window:\n        return []\n    out = []\n    s = sum(xs[:window])\n    out.append(s / window)\n    for i in range(window, len(xs)):\n        s += xs[i] - xs[i - window]\n        out.append(s / window)\n    return out\n"),
    ("Write a Python function `csv_to_dicts(path)` that reads a CSV file with header into a list of dicts.",
     "import csv\n\ndef csv_to_dicts(path):\n    with open(path, newline='', encoding='utf-8-sig') as f:\n        return [dict(row) for row in csv.DictReader(f)]\n"),
    ("Write a Python generator `primes(limit)` that yields all prime numbers up to limit using a sieve.",
     "def primes(limit):\n    if limit < 2:\n        return\n    sieve = bytearray(b'\\x01') * (limit + 1)\n    sieve[0:2] = b'\\x00\\x00'\n    for p in range(2, int(limit ** 0.5) + 1):\n        if sieve[p]:\n            sieve[p * p::p] = b'\\x00' * (((limit - p * p) // p) + 1)\n    for i, flag in enumerate(sieve):\n        if flag:\n            yield i\n"),
    ("Write a Python function `dict_diff(a, b)` returning keys whose values differ between two dicts.",
     "def dict_diff(a, b):\n    keys = set(a) | set(b)\n    return {k: (a.get(k), b.get(k)) for k in keys if a.get(k) != b.get(k)}\n"),
    ("Write a bash one-liner/script that counts occurrences of each error line in a log file containing 'ERROR'.",
     "#!/usr/bin/env bash\ngrep 'ERROR' \"$1\" | sort | uniq -c | sort -nr\n"),
    ("Write a Python function `safe_div(a, b, default=0.0)` that returns default when b == 0 or inputs are None.",
     "def safe_div(a, b, default=0.0):\n    if a is None or b is None or b == 0:\n        return default\n    return a / b\n"),
    ("Write a Python context manager `Timer()` that records elapsed seconds in attribute `.elapsed` on exit.",
     "import time\n\nclass Timer:\n    def __enter__(self):\n        self._t0 = time.perf_counter()\n        self.elapsed = 0.0\n        return self\n    def __exit__(self, exc_type, exc, tb):\n        self.elapsed = time.perf_counter() - self._t0\n        return False\n"),
]
assert len(CODE_30) == 30


def main():
    all_q = extract_gsm8k_questions()
    if len(all_q) < 86:
        raise SystemExit(f"expected >=86 unique GSM8K questions, got {len(all_q)}")
    # Deterministic, leakage-free split: hold out 40 for validation, rest for corpus.
    val_q = all_q[:40]
    train_q = all_q[40:]

    # ---- validation 100 prompts ----
    recs = []
    for i, (p, a) in enumerate(ZH_QA_30):
        recs.append({"id": f"zh_qa_{i:02d}", "category": "zh_qa",
                     "prompt": p, "reference": a, "max_tokens": 256})
    for i, (p, a) in enumerate(CODE_30):
        recs.append({"id": f"code_{i:02d}", "category": "code",
                     "prompt": p, "reference": a, "max_tokens": 256})
    for i, q in enumerate(val_q):
        recs.append({"id": f"en_gsm8k_{i:02d}", "category": "en_reasoning",
                     "prompt": "Solve the following math problem step by step and give the final numeric answer.\n\n" + q,
                     "reference": "", "max_tokens": 256})
    assert len(recs) == 100, len(recs)
    with open(OUT / "real_diverse_100.jsonl", "w", encoding="utf-8") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # ---- training corpus ----
    parts = []
    # 1) GSM8K/PC90-style train questions (repeated to mimic long-context PC90 text)
    train_gsm_text = " ".join(train_q)
    pc90_block = " ".join(train_q)
    parts.append(pc90_block * 20)  # ~ several hundred K tokens
    # 2) repo markdown docs (Chinese/English)
    md_files = sorted(REPO.glob("*.md")) + sorted((REPO / "native_QMAQ_C1a").glob("**/*.md"))
    md_root = sorted((REPO / "benchmark/docs").glob("source_zh_cn/**/*.md"))[:30]
    md_root += sorted((REPO / "benchmark/docs").glob("source_en/**/*.md"))[:30]
    for p in md_files + md_root:
        try:
            parts.append(p.read_text(encoding="utf-8", errors="ignore"))
        except Exception:
            pass
    # 3) source code (Python / shell) for code-generation token distribution
    code_files = []
    code_files += sorted((Path("/vllm-workspace/vllm-ascend/vllm_ascend/ops")).glob("**/*.py"))
    code_files += sorted((Path("/vllm-workspace/vllm-ascend/vllm_ascend/worker/v2")).glob("**/*.py"))
    code_files += sorted((Path("/vllm-workspace/vllm/vllm/model_executor/models")).glob("qwen*.py"))
    code_files += sorted((REPO / "native_QMAQ_C1a").glob("scripts/*"))
    code_files += sorted((REPO / "diag_tp1_20261216").glob("*.sh"))
    for p in code_files:
        if p.is_file():
            try:
                parts.append(p.read_text(encoding="utf-8", errors="ignore"))
            except Exception:
                pass
    # 4) chat template
    ct = Path("/mnt/share/s00910136/Qwen3.8-27B-w8a8c8-mxfp8/master/chat_template.jinja")
    if ct.exists():
        parts.append(ct.read_text(encoding="utf-8", errors="ignore"))
    corpus_text = "\n\n".join(parts)
    (OUT / "corpus_train.txt").write_text(corpus_text, encoding="utf-8")

    summary = {
        "gsm8k_unique_total": len(all_q),
        "gsm8k_val_questions": len(val_q),
        "gsm8k_train_questions": len(train_q),
        "validation_total": len(recs),
        "validation_by_category": {
            "zh_qa": 30, "code": 30, "en_reasoning": 40,
        },
        "corpus_chars": len(corpus_text),
        "gsm8k_train_text_chars": len(train_gsm_text),
        "md_files": len(md_files) + len(md_root),
        "code_files": len(code_files),
    }
    (OUT / "split_summary.json").write_text(json.dumps(summary, indent=2, ensure_ascii=False))
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
