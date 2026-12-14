# 果篮子研究简报引擎

**Research Brief Engine · 本地中文摘要与关键词提取**

把多篇中文研究材料整理成一份研究简报：提取整体关键词、找出跨文档共同主题、为每篇文档摘录要点，并生成待核对清单。全部在本地运行，不调用任何外部模型或接口，适合处理尚未公开的研究草稿。

> 仓库内置的是**演示用途编写的示例研究材料**，简报内容仅用于展示流程，不代表真实市场观点或真实事件。

## 功能

| 模块 | 说明 |
| --- | --- |
| 文本读取 | 读取 Markdown / 文本文件或整个目录，自动识别标题 |
| 中文分词 | 基于相邻字共现统计的分词，结合领域词表，不依赖外部分词库 |
| 关键词提取 | TextRank 词图，输出相对权重 |
| 抽取式摘要 | TextRank 句图，按原文顺序摘录要点 |
| 跨文档主题 | 找出在多篇文档中共同出现的关键词 |
| 待核对清单 | 提醒回到原文核对事实、数字与限定条件 |

## 结构

```text
src/brief_engine/
  __main__.py    分词、关键词、摘要、主题与简报输出
samples/
  01_market_structure_sample.md   示例材料：市场结构观察方法
  02_onchain_observation_sample.md 示例材料：链上观察记录方法
  03_ai_tools_sample.md           示例材料：研究流程中的人工智能工具
docs/
  brief.md       示例研究简报
  brief.json     示例简报数据
```

## 运行

只依赖 Python 3.9+ 标准库，无需安装第三方包。

```bash
PYTHONPATH=src python3 -m brief_engine
```

处理自己的材料：

```bash
PYTHONPATH=src python3 -m brief_engine path/to/notes/ --sentences 4 --keywords 12 --out output
```

输出：

- `brief.md` 研究简报
- `brief.json` 关键词、摘要与主题数据

默认示例简报见 [docs/brief.md](docs/brief.md)。

## 说明

- 摘要是从原文中摘录的句子，可能遗漏限定条件，重要结论请回到原文核对。
- 语料较少时，关键词结果会受词表覆盖程度影响。

---

果篮子 · 以研究驱动判断
