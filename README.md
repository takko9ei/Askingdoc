# Askingdoc

> Long-document RAG Q&A system with page-level citation. STEP0 skeleton --
> sections below are placeholders, filled in as each STEP lands.

## 简介

<!-- TODO STEP7: one-paragraph pitch -- what it does, why RAG, why this doc type -->

## 架构

<!-- TODO STEP7: ASCII diagram of the offline ingest pipeline and the
     online query pipeline -->

## 快速开始

在仓库根目录使用 Python 3.12 安装依赖。

```sh
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
```

真实问答需要两个兼容 OpenAI API 的端点。复制 `.env.example` 为 `.env`，填写 Embedding 与 LLM 的地址和密钥。将有文本层的 PDF 放到 `config.yaml` 的 `paths.pdf` 所指位置。默认配置只处理前 150 页。

```sh
python -m src.ingest.parser
python -m src.ingest.chunker
python -m src.ingest.indexer
python -m src.cli
```

在 CLI 输入问题，或用 `:quit` 退出。PDF 或嵌入模型变更后重新运行解析和切分，再用 `python -m src.ingest.indexer --rebuild` 重建索引。

以下自检用临时生成的两页 PDF，实际运行解析、切分、Chroma 建索引与检索及 CLI 问答，并核对 CLI 输出的样例答案和第 2 页引文。嵌入和答案使用固定的 stub，无需模型密钥。首次运行切分时，依赖库可能下载分词资源。

```sh
python -m unittest discover -s tests -p smoke_qa.py -v
```

## 消融实验结果

<!-- TODO STEP6/7: four-row table (baseline/hybrid/rerank/full) with
     Recall@5, Recall@20, MRR on the FULL dataset -->

## 设计决策

<!-- TODO STEP7: for each of RAG-vs-long-context, hybrid retrieval + RRF,
     two-stage retrieve-then-rerank, small-to-big -- state the problem,
     the solution, and the cost -->

## 已知限制

<!-- TODO STEP7: table of limitation / cause / possible follow-up, at
     minimum: scanned-page OCR, multi-column spec tables, UI icon glyphs -->

## Future Work

<!-- TODO STEP7/8 -->
