import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pymupdf

from src import cli
from src.config import load_config
from src.ingest import chunker, indexer, parser


class QuestionAnswerSmokeTest(unittest.TestCase):
    def test_cli_answers_from_a_two_page_pdf(self):
        passage = "The lighthouse opens at nine in the morning."
        question = "When does the lighthouse open?"
        expected_answer = "It opens at nine in the morning (page 2)."

        def embed(*, model, input):
            return SimpleNamespace(
                data=[SimpleNamespace(embedding=[1.0, 0.0, 0.0]) for _ in input],
            )

        client = Mock()
        client.embeddings.create.side_effect = embed
        client.chat.completions.create.return_value = SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=expected_answer))],
        )

        with tempfile.TemporaryDirectory() as workspace:
            root = Path(workspace)
            cfg = load_config({
                "dev.enabled": True,
                "dev.max_pages": 2,
                "paths.pdf": str(root / "sample.pdf"),
                "paths.blocks": str(root / "blocks.jsonl"),
                "paths.parents": str(root / "parents.jsonl"),
                "paths.children": str(root / "children.jsonl"),
                "paths.chroma_dir": str(root / "chroma"),
                "paths.bm25": str(root / "bm25.pkl"),
                "retrieval.use_bm25": False,
                "retrieval.use_rerank": False,
                "retrieval.use_small_to_big": False,
            })

            with pymupdf.open() as document:
                document.new_page()
                document.new_page().insert_text((72, 120), passage)
                document.save(cfg.paths.pdf)

            output = io.StringIO()
            with (
                patch("src.ingest.indexer.OpenAI", return_value=client),
                patch("src.retrieval.search.OpenAI", return_value=client),
                patch("src.generation.answerer.OpenAI", return_value=client),
                patch("src.cli.load_config", return_value=cfg),
                patch("builtins.input", side_effect=[question, ":quit"]),
                contextlib.redirect_stdout(output),
            ):
                parser.parse_pdf(cfg)
                _, children = chunker.build_index_units(cfg)
                stats = indexer.build_vector_index(cfg, children)
                cli.main()

        self.assertEqual(stats["indexed"], 1)
        self.assertEqual(client.embeddings.create.call_count, 2)
        client.chat.completions.create.assert_called_once()
        prompt = client.chat.completions.create.call_args.kwargs["messages"][0]["content"]
        self.assertIn(f"[来源: 第2页]\n{passage}", prompt)
        self.assertIn(question, prompt)
        self.assertIn(expected_answer, output.getvalue())
        self.assertIn("[p.2]", output.getvalue())
