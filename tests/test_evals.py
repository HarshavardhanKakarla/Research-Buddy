import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from langchain_core.documents import Document
from evals.run import (
    EvalCase,
    EvalGrade,
    load_dataset,
    run_evaluation,
    score_retrieval_evidence,
    summarize_results,
)
from src.config import Settings
from src.schemas import StructuredAnswer


class EvaluationTests(unittest.TestCase):
    def test_bundled_dataset_has_existing_documents_and_cases(self):
        dataset_path = Path(__file__).resolve().parents[1] / "evals" / "dataset.json"
        dataset, document_paths = load_dataset(dataset_path)

        self.assertEqual(len(dataset.cases), 4)
        self.assertEqual(len(document_paths), 2)
        self.assertTrue(all(path.is_file() for path in document_paths))
        corpus = "\n".join(
            path.read_text(encoding="utf-8").casefold() for path in document_paths
        )
        for case in dataset.cases:
            for passage in case.expected_evidence:
                self.assertIn(passage.casefold(), corpus)

    def test_answerable_case_requires_expected_evidence(self):
        with self.assertRaises(ValueError):
            EvalCase(
                name="missing-evidence",
                question="Question",
                reference_answer="Reference",
            )

    def test_retrieval_evidence_uses_case_insensitive_exact_passages(self):
        case = EvalCase(
            name="retrieval",
            question="Question",
            reference_answer="Reference",
            expected_evidence=["Recall@5 was 0.82.", "Missing sentence."],
        )
        docs = [
            SimpleNamespace(
                page_content="The pilot reported recall@5 was 0.82.",
                metadata={"source": "paper.txt"},
            )
        ]

        result = score_retrieval_evidence(case.expected_evidence, docs)

        self.assertEqual(result["recall"], 0.5)
        self.assertEqual(result["found"], ["Recall@5 was 0.82."])
        self.assertEqual(result["missing"], ["Missing sentence."])

    def test_summary_metrics_are_weighted_by_expected_evidence(self):
        results = [
            {
                "retrieval_evidence": {
                    "recall": 1.0,
                    "found": ["one", "two"],
                    "missing": [],
                },
                "judge": {
                    "correctness": 5,
                    "groundedness": 4,
                    "completeness": 5,
                    "instruction_adherence": 4,
                },
            },
            {
                "retrieval_evidence": {
                    "recall": 0.0,
                    "found": [],
                    "missing": ["three"],
                },
                "judge": {
                    "correctness": 3,
                    "groundedness": 2,
                    "completeness": 3,
                    "instruction_adherence": 4,
                },
            },
        ]

        metrics = summarize_results(results)

        self.assertAlmostEqual(metrics["evidence_recall"], 2 / 3)
        self.assertAlmostEqual(metrics["mean_quality"], 3.75)
        self.assertAlmostEqual(metrics["mean_groundedness"], 3.0)

    def test_run_evaluation_uses_temporary_namespace_and_cleans_it(self):
        dataset_path = Path(__file__).resolve().parents[1] / "evals" / "dataset.json"
        dataset, document_paths = load_dataset(dataset_path)
        docs = [
            Document(
                page_content=(
                    "Hybrid retrieval combines BM25 keyword search with dense-vector "
                    "similarity. The pilot used 120 questions and reported Recall@5 "
                    "of 0.82. The study used 80 technical-support questions and "
                    "reported Recall@5 of 0.76."
                ),
                metadata={"source": "paper_alpha.txt", "section": "methods"},
            )
        ]
        answer = StructuredAnswer(summary="Supported answer.", sources=["paper_alpha.txt"])
        grade = EvalGrade(
            correctness=5,
            groundedness=5,
            completeness=5,
            instruction_adherence=5,
            feedback="Matches the evidence.",
        )

        with (
            patch("evals.run.ensure_index") as ensure_index,
            patch("evals.run.ingest_file") as ingest_file,
            patch("evals.run.retrieve", return_value=docs) as retrieve,
            patch("evals.run.answer_from_documents", return_value=answer),
            patch("evals.run._grade_case", return_value=grade),
            patch("evals.run.ChatOpenAI"),
            patch("evals.run.delete_namespace") as delete_namespace,
        ):
            report = run_evaluation(
                dataset,
                document_paths,
                Settings(openai_api_key="test", pinecone_api_key="test"),
            )

        self.assertTrue(report["passed"])
        self.assertEqual(len(report["cases"]), len(dataset.cases))
        self.assertEqual(retrieve.call_count, len(dataset.cases))
        self.assertEqual(ingest_file.call_count, len(document_paths))
        ensure_index.assert_called_once()
        namespace = delete_namespace.call_args.args[1]
        self.assertTrue(namespace.startswith("rb-eval-"))
        self.assertEqual(delete_namespace.call_count, 1)


if __name__ == "__main__":
    unittest.main()
