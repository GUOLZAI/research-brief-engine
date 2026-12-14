"""果篮子研究简报引擎。

纯标准库实现：
- 中文分词：基于相邻字共现的凝固度与自由度（无需词典）
- 关键词：TextRank 词图
- 摘要：TextRank 句图（余弦相似度）
- 跨文档主题：关键词共现聚类
所有处理都在本地完成，不调用任何外部模型或接口。
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path

from . import __version__

CJK = re.compile(r"[\u4e00-\u9fff]+")
LATIN = re.compile(r"[A-Za-z][A-Za-z0-9\-]+")
SENT_SPLIT = re.compile(r"(?<=[。！？!?；;])|\n+")

STOPWORDS = set("""
的 了 和 是 在 也 都 就 而 及 与 或 把 被 让 对 从 到 为 以 于 中 上 下 之 其 这 那 有 没有 不 会 能 要 可以 可能 应当 应该
一个 一种 一些 这个 那个 这些 那些 什么 如何 如果 因为 所以 但是 但 并 并且 以及 等 等等 更 最 很 还 再 又 只 只是
我们 他们 自己 时 时候 之后 之前 进行 需要 使用 通过 作为 不是 不等于 不同 各 每 所 则 却 即 已 已经 仍然 比较
示例 文本 材料 用于 演示 仅 代表 任何 真实 本文 一份 一种 第一 第二 先 再看 哪些 是否 多少
能说明 会让 容易 适合 直接 分别 描述 同样 可能 应当 值得 必须 需要 看作
""".split())


# 领域基础词表：补充小语料下统计分词难以识别的常用研究词汇
LEXICON = set("""
市场 观察 数据 来源 统计 口径 成交量 收盘 时间 定义 比较 价格 变化 波动 回撤 区间 收益 起点 终点 中间 经历
均线 趋势 状态 预测 工具 描述 相对 位置 当前 结构 语言 相关性 资产 环境 分化 注明 计算 港股 美股 交易 时段
跨市场 对齐 节假日 安排 日期 缺少 对应 宏观 信息 影响 路径 固定 事件 区分 事实 反应 个人 解读 记录 写清楚
依据 核实 内容 结论 链上 公开 解读 地址 标记 依赖 第三方 错误 直接 资金 流向 判断 大额 转账 交易所 内部
调拨 协议 合约 交互 真实 转移 金额 大小 误读 权限 风险 升级 暂停 金库 控制 时间锁 值得 授权 额度 异常
情况 提示 得出 对象 跨链 重复 计数 同一 流入 流出 分别 治理 提案 投票 阶段 结果 执行 通过 交易哈希 哈希
区块 高度 后续 复核 基础 待核实 人工 智能 人工智能 处理 整理 归类 摘要 工作 资料 结构化 笔记 节省 手工
压缩 丢失 关键 限定 条件 阅读 回到 原文 重要 生成式 看似 合理 准确 涉及 数字 引用 必须 逐项 本地 运行
上传 外部 服务 适合 尚未 研究 草稿 输出 保留 追溯 过程 输入 文件 参数 生成 方便 复现 同一 流程 环节
稳妥 方式 研究者 完成 容易 确定 核对 确认 第一步 注意 不一致 意义 观察者
""".split())


def read_document(path: Path) -> tuple[str, str]:
    text = path.read_text(encoding="utf-8")
    title = path.stem
    body_lines = []
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("#") and title == path.stem:
            title = s.lstrip("#").strip()
            continue
        if s.startswith(">"):
            continue
        body_lines.append(s)
    return title, "\n".join(body_lines)


def split_sentences(text: str) -> list[str]:
    out = []
    for part in SENT_SPLIT.split(text):
        s = (part or "").strip().lstrip("-*0123456789. ").strip()
        if len(CJK.findall(s)) and len(s) >= 6:
            out.append(s)
    return out


def _entropy(counter: Counter) -> float:
    total = sum(counter.values())
    if total == 0:
        return 0.0
    return -sum((c / total) * math.log(c / total) for c in counter.values())


class Segmenter:
    """无词典中文分词：统计 n-gram 频次，按凝固度筛选候选词，再做最大概率切分。"""

    def __init__(self, max_len: int = 4, min_count: int = 2):
        self.max_len = max_len
        self.min_count = min_count
        self.freq: Counter = Counter()
        self.left: dict[str, Counter] = defaultdict(Counter)
        self.right: dict[str, Counter] = defaultdict(Counter)
        self.total = 0
        self.vocab: dict[str, float] = {}

    def fit(self, texts: list[str]) -> "Segmenter":
        for text in texts:
            for run in CJK.findall(text):
                self.total += len(run)
                for n in range(1, self.max_len + 1):
                    for i in range(len(run) - n + 1):
                        g = run[i:i + n]
                        self.freq[g] += 1
                        if i > 0:
                            self.left[g][run[i - 1]] += 1
                        if i + n < len(run):
                            self.right[g][run[i + n]] += 1
        for g, c in self.freq.items():
            if len(g) == 1:
                self.vocab[g] = 0.0
                continue
            if c < self.min_count:
                continue
            p = c / max(self.total, 1)
            cohesion = min(
                p / ((self.freq[g[:k]] / self.total) * (self.freq[g[k:]] / self.total))
                for k in range(1, len(g))
            )
            freedom = min(_entropy(self.left[g]), _entropy(self.right[g]))
            if cohesion >= 8 and (freedom >= 0.3 or c >= 4):
                self.vocab[g] = math.log(cohesion) + freedom
        for w in LEXICON:
            self.vocab[w] = max(self.vocab.get(w, 0.0), 6.0)
            self.freq[w] = max(self.freq[w], 2)
        return self

    def cut(self, text: str) -> list[str]:
        tokens: list[str] = []
        pos = 0
        for m in list(CJK.finditer(text)) + [None]:
            end = m.start() if m else len(text)
            tokens += [w.lower() for w in LATIN.findall(text[pos:end]) if len(w) > 1]
            if m:
                tokens += self._cut_run(m.group())
                pos = m.end()
        return tokens

    def _cut_run(self, run: str) -> list[str]:
        n = len(run)
        best = [(-1e18, 0)] * (n + 1)
        best[0] = (0.0, 0)
        for i in range(n):
            if best[i][0] <= -1e17:
                continue
            for L in range(1, self.max_len + 1):
                if i + L > n:
                    break
                g = run[i:i + L]
                if g not in self.vocab:
                    continue
                score = best[i][0] + (self.vocab[g] if L > 1 else -1.0) + math.log(self.freq[g] + 1) * 0.5
                if score > best[i + L][0]:
                    best[i + L] = (score, L)
        out, i = [], n
        while i > 0:
            L = best[i][1] or 1
            out.append(run[i - L:i])
            i -= L
        return list(reversed(out))


def content_words(tokens: list[str]) -> list[str]:
    return [t for t in tokens if t not in STOPWORDS and (len(t) > 1 or t.isascii()) and not t.isdigit()]


def textrank_words(sentences_tokens: list[list[str]], window: int = 4, top: int = 12) -> list[tuple[str, float]]:
    graph: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    nodes = set()
    for toks in sentences_tokens:
        words = content_words(toks)
        nodes.update(words)
        for i, w in enumerate(words):
            for j in range(i + 1, min(i + window, len(words))):
                v = words[j]
                if v != w:
                    graph[w][v] += 1
                    graph[v][w] += 1
    score = {n: 1.0 for n in nodes}
    for _ in range(40):
        new = {}
        for n in nodes:
            s = 0.0
            for v, wgt in graph[n].items():
                denom = sum(graph[v].values())
                if denom:
                    s += wgt / denom * score[v]
            new[n] = 0.15 + 0.85 * s
        score = new
    ranked = sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))
    if not ranked:
        return []
    mx = ranked[0][1]
    return [(w, round(s / mx, 4)) for w, s in ranked[:top]]


def _tf(tokens: list[str]) -> Counter:
    return Counter(content_words(tokens))


def _cosine(a: Counter, b: Counter) -> float:
    if not a or not b:
        return 0.0
    dot = sum(v * b[k] for k, v in a.items() if k in b)
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return dot / (na * nb) if na and nb else 0.0


def textrank_sentences(sent_tokens: list[list[str]], top: int) -> list[int]:
    n = len(sent_tokens)
    if n == 0:
        return []
    tfs = [_tf(t) for t in sent_tokens]
    sim = [[0.0] * n for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            s = _cosine(tfs[i], tfs[j])
            sim[i][j] = sim[j][i] = s
    score = [1.0] * n
    for _ in range(40):
        new = []
        for i in range(n):
            s = 0.0
            for j in range(n):
                denom = sum(sim[j])
                if i != j and denom:
                    s += sim[i][j] / denom * score[j]
            new.append(0.15 + 0.85 * s)
        score = new
    idx = sorted(range(n), key=lambda i: -score[i])[:top]
    return sorted(idx)


def collect_inputs(paths: list[str]) -> list[Path]:
    files: list[Path] = []
    for p in paths:
        path = Path(p)
        if path.is_dir():
            files += sorted(x for x in path.iterdir() if x.suffix.lower() in (".md", ".txt"))
        elif path.exists():
            files.append(path)
        else:
            raise FileNotFoundError(p)
    return files


def analyze(files: list[Path], summary_n: int = 3, keyword_n: int = 10) -> dict:
    docs = []
    for f in files:
        title, body = read_document(f)
        docs.append({"file": f.name, "title": title, "sentences": split_sentences(body)})
    seg = Segmenter().fit([s for d in docs for s in d["sentences"]])
    all_tokens: list[list[str]] = []
    for d in docs:
        d["tokens"] = [seg.cut(s) for s in d["sentences"]]
        all_tokens += d["tokens"]
        d["keywords"] = textrank_words(d["tokens"], top=keyword_n)
        picked = textrank_sentences(d["tokens"], summary_n)
        d["summary"] = [d["sentences"][i] for i in picked]
    overall = textrank_words(all_tokens, top=keyword_n + 5)
    # 跨文档主题：以整体关键词为中心，找出共同提到该关键词的文档
    themes = []
    for kw, _ in overall:
        hit = [d["title"] for d in docs if any(kw in s for s in d["sentences"])]
        if len(hit) >= 2:
            themes.append({"keyword": kw, "documents": hit})
    return {
        "generated_at": dt.datetime.now().strftime("%Y-%m-%d %H:%M"),
        "documents": docs,
        "overall_keywords": overall,
        "themes": themes[:8],
        "sentence_count": sum(len(d["sentences"]) for d in docs),
    }


def build_markdown(result: dict, sample: bool) -> str:
    L = ["# 果篮子研究简报 · Research Brief", ""]
    if sample:
        L += ["> **示例说明**：本简报由仓库内的**示例研究材料**生成，材料内容为演示用途编写，不代表真实市场观点、真实链上事件或对任何产品的评价。", ""]
    L += [f"- 文档数量：{len(result['documents'])} 篇",
          f"- 句子数量：{result['sentence_count']} 句",
          f"- 生成时间：{result['generated_at']}",
          f"- 方法：统计分词（结合领域词表）+ TextRank 关键词与抽取式摘要（本地运行，不调用外部模型）",
          f"- 工具版本：{__version__}", ""]
    L += ["## 一、整体关键词", "", "| 排名 | 关键词 | 相对权重 |", "| ---: | --- | --- |"]
    for i, (w, s) in enumerate(result["overall_keywords"], 1):
        L.append(f"| {i} | {w} | `{'█' * max(1, round(s * 12))}` {s:.2f} |")
    L.append("")
    L += ["## 二、跨文档共同主题", ""]
    if result["themes"]:
        L += ["| 关键词 | 涉及文档 |", "| --- | --- |"]
        for t in result["themes"]:
            L.append(f"| {t['keyword']} | {'；'.join(t['documents'])} |")
    else:
        L.append("没有在多篇文档中共同出现的关键词。")
    L.append("")
    L += ["## 三、分文档摘要", ""]
    for i, d in enumerate(result["documents"], 1):
        L += [f"### {i}. {d['title']}", "", f"- 来源文件：`{d['file']}`　句子数：{len(d['sentences'])}",
              f"- 关键词：{'、'.join(w for w, _ in d['keywords'])}", "", "**要点摘录**", ""]
        for s in d["summary"]:
            L.append(f"> {s}")
            L.append("")
    L += ["## 四、待核对清单", ""]
    for d in result["documents"]:
        L.append(f"- [ ] {d['title']}：摘要中的事实、数字与限定条件，回到原文逐项核对。")
    L += ["", "---", "", "果篮子 · 以研究驱动判断 · 摘要用于整理，核对仍需回到原文。", ""]
    return "\n".join(L)


def main(argv=None) -> int:
    here = Path(__file__).resolve()
    default = here.parents[2] / "samples"
    p = argparse.ArgumentParser(description="果篮子研究简报引擎：本地中文研究材料摘要与关键词提取")
    p.add_argument("inputs", nargs="*", help="Markdown / 文本文件或目录（默认使用仓库内示例材料）")
    p.add_argument("--out", default="output", help="输出目录（默认 output）")
    p.add_argument("--sentences", type=int, default=3, help="每篇文档摘录的句子数（默认 3）")
    p.add_argument("--keywords", type=int, default=10, help="每篇文档的关键词数量（默认 10）")
    a = p.parse_args(argv)
    inputs = a.inputs or ([str(default)] if default.exists() else [])
    if not inputs:
        p.error("请指定输入文件或目录")
    files = collect_inputs(inputs)
    if not files:
        p.error("没有找到 .md 或 .txt 文件")
    sample = not a.inputs
    result = analyze(files, a.sentences, a.keywords)
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "brief.md").write_text(build_markdown(result, sample), encoding="utf-8")
    slim = dict(result)
    slim["sample_input"] = sample
    slim["documents"] = [{k: v for k, v in d.items() if k != "tokens"} for d in result["documents"]]
    (out / "brief.json").write_text(json.dumps(slim, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"果篮子研究简报引擎 v{__version__} · {len(files)} 篇文档，{result['sentence_count']} 句" + ("（示例材料）" if sample else ""))
    print("  整体关键词：" + "、".join(w for w, _ in result["overall_keywords"]))
    for d in result["documents"]:
        print(f"  [{d['title']}] 关键词：" + "、".join(w for w, _ in d["keywords"][:6]))
        for s in d["summary"]:
            print(f"     - {s}")
    print(f"输出目录：{out.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
