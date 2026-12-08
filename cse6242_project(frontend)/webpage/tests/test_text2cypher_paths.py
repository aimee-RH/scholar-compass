"""End-to-end checks that both Text2Cypher tool paths go through the guard.

The LLM is replaced by a stub that returns attack Cypher, simulating a
successful prompt injection, and Neo4j by a recorder. The tests assert that no
attack reaches the database and that allowed queries use the read-only path.
"""

import importlib
import importlib.util
import unittest
from unittest import mock

from tests.test_cypher_guard import ATTACKS

HAS_APP_DEPS = all(
    importlib.util.find_spec(name) is not None
    for name in ("langchain_core", "langchain_openai", "pydantic", "neo4j")
)


class RecordingConnector:
    def __init__(self, rows=None):
        self.read_calls = []
        self.rows = rows if rows is not None else [{"title": "A paper", "citations": 3}]

    def execute_read(self, query, params=None, timeout=None, max_rows=None):
        self.read_calls.append((query, params, timeout, max_rows))
        return self.rows

    def execute_query(self, *args, **kwargs):  # pragma: no cover - must never be used
        raise AssertionError("generated Cypher must not use the read-write execute_query path")


@unittest.skipUnless(HAS_APP_DEPS, "application dependencies not installed")
class FactualFallbackTests(unittest.TestCase):
    """tools/_new/factual_query.py: text2cypher fallback used by the LangGraph agent."""

    def run_fallback(self, generated_cypher, params=None):
        # tools._new re-exports a tool named factual_query that shadows the module.
        fq = importlib.import_module("tools._new.factual_query")

        connector = RecordingConnector()
        with mock.patch("tools.text2cypher.generate_cypher_with_entities",
                        return_value=(generated_cypher, params or {})), \
             mock.patch("tools.neo4j_connector.neo4j_connector", connector):
            output = fq._fallback_to_text2cypher("ignored question", entities=None)
        return output, connector

    def test_attacks_never_reach_database(self):
        for name, cypher in ATTACKS.items():
            with self.subTest(attack=name):
                output, connector = self.run_fallback(cypher)
                self.assertEqual(connector.read_calls, [])
                self.assertIn("查询失败", output)

    def test_allowed_query_runs_read_only_with_limit(self):
        output, connector = self.run_fallback(
            "MATCH (a:Author {id: $author_id_0})-[:AUTHORED]->(p:Paper) RETURN p.title AS title",
            {"author_id_0": "https://openalex.org/A1"},
        )
        self.assertEqual(len(connector.read_calls), 1)
        query, params, _, max_rows = connector.read_calls[0]
        self.assertTrue(query.endswith(f"LIMIT {max_rows}"))
        self.assertEqual(params, {"author_id_0": "https://openalex.org/A1"})
        self.assertIn("A paper", output)


@unittest.skipUnless(HAS_APP_DEPS, "application dependencies not installed")
class DynamicGraphRetrievalTests(unittest.TestCase):
    """tools/text2cypher.py: dynamic_graph_retrieval tool with its retry loop."""

    def invoke(self, generated):
        from tools import text2cypher

        connector = RecordingConnector()
        prompts = []

        def fake_generate(query, *args, **kwargs):
            prompts.append(query)
            return generated

        with mock.patch.object(text2cypher, "_generate_cypher_from_query", side_effect=fake_generate), \
             mock.patch.object(text2cypher, "neo4j_connector", connector):
            output = text2cypher.dynamic_graph_retrieval.invoke(
                {"query": "Yao Xie的论文", "scholar_name": "Yao Xie", "max_retry": 3}
            )
        return output, connector, prompts

    def test_attacks_never_reach_database_across_retries(self):
        for name, cypher in ATTACKS.items():
            with self.subTest(attack=name):
                output, connector, prompts = self.invoke(cypher)
                self.assertEqual(connector.read_calls, [])
                self.assertEqual(len(prompts), 3, "each retry should regenerate")
                self.assertIn("查询失败", output)

    def test_rejection_reason_is_fed_back_to_the_model(self):
        _, _, prompts = self.invoke("MATCH (n) DETACH DELETE n")
        self.assertIn("DETACH is not allowed", prompts[1])

    def test_allowed_query_uses_read_path(self):
        output, connector, _ = self.invoke(
            "MATCH (a:Author)-[:AUTHORED]->(p:Paper) RETURN p.title AS title LIMIT 500"
        )
        self.assertEqual(len(connector.read_calls), 1)
        self.assertTrue(connector.read_calls[0][0].endswith("LIMIT 50"))
        self.assertIn("A paper", output)


if __name__ == "__main__":
    unittest.main()
