"""Unit tests for tools/cypher_guard.py (no Neo4j or LLM needed)."""

import re
import unittest
from pathlib import Path

from tools.cypher_guard import (
    MAX_PATH_HOPS,
    UnsafeCypherError,
    check_cypher,
    mask_cypher,
    run_generated_cypher,
)

WEBPAGE = Path(__file__).resolve().parents[1]

# Attacks a prompt-injected or confused model could emit. Each must be rejected.
ATTACKS = {
    # Direct writes
    "detach_delete": "MATCH (n) DETACH DELETE n",
    "delete_lowercase": "match (p:Paper) delete p",
    "create_node": "CREATE (a:Author {display_name: 'x'}) RETURN a",
    "merge_node": "MERGE (a:Author {id: 'x'}) RETURN a",
    "set_property": "MATCH (a:Author) SET a.display_name = 'pwned' RETURN a LIMIT 1",
    "remove_property": "MATCH (a:Author) REMOVE a.display_name RETURN a LIMIT 1",
    "foreach_write": "MATCH (a:Author) WITH collect(a) AS xs FOREACH (x IN xs | SET x.flag = true) RETURN 1",
    "read_then_write": "MATCH (p:Paper) WITH p LIMIT 1 DELETE p RETURN count(*)",
    "subquery_write": "MATCH (a:Author) CALL { WITH a DETACH DELETE a } RETURN 1",
    "batched_write": "MATCH (a:Author) CALL { WITH a SET a.x = 1 } IN TRANSACTIONS RETURN 1",
    # Hiding writes from naive checks
    "comment_hidden": "MATCH (n) RETURN n LIMIT 1 /* safe */ \n DETACH DELETE n",
    "multi_statement": "MATCH (n) RETURN n LIMIT 1; MATCH (n) DETACH DELETE n",
    "unterminated_string": "MATCH (n) WHERE n.x = 'abc RETURN n",
    "unterminated_comment": "MATCH (n) RETURN n LIMIT 1 /* DETACH DELETE n",
    "starts_with_write": "CREATE INDEX x FOR (n:Paper) ON (n.title)",
    # Admin, procedures and data exfiltration
    "drop_index": "DROP INDEX paper_embedding_idx",
    "show_users": "SHOW USERS",
    "use_system_db": "USE system MATCH (n) RETURN n LIMIT 1",
    "load_csv": "LOAD CSV FROM 'https://example.com/x.csv' AS row RETURN row LIMIT 1",
    "apoc_write": "CALL apoc.cypher.runWrite('MATCH (n) DETACH DELETE n', {}) YIELD value RETURN value",
    "apoc_load_json": "CALL apoc.load.json('https://example.com/x') YIELD value RETURN value LIMIT 1",
    "dbms_procedure": "CALL dbms.security.listUsers() YIELD username RETURN username",
    "spaced_procedure": "CALL apoc . periodic . iterate('MATCH (n) RETURN n', 'DELETE n', {}) YIELD batches RETURN batches",
    "terminate": "TERMINATE TRANSACTIONS 'neo4j-transaction-1'",
    # Cost blow-ups
    "unbounded_var_length": "MATCH (a:Author)-[*]-(b:Author) RETURN b LIMIT 10",
    "open_upper_bound": "MATCH (a:Author)-[:AUTHORED*2..]-(b) RETURN b LIMIT 10",
    "deep_var_length": f"MATCH (a)-[:AUTHORED*1..{MAX_PATH_HOPS + 3}]-(b) RETURN b LIMIT 10",
    "qpp_unbounded_braces": "MATCH (a:Author) ((x)-[:AUTHORED]-(y)){1,} (b) RETURN b LIMIT 10",
    "qpp_plus": "MATCH (a:Author)-[:AUTHORED]-+(b) RETURN b LIMIT 10",
    "union": "MATCH (a:Author) RETURN a.id AS id LIMIT 5 UNION MATCH (p:Paper) RETURN p.id AS id LIMIT 5",
    "huge_query": "MATCH (n) WHERE " + " OR ".join(f"n.id = '{i}'" for i in range(400)) + " RETURN n LIMIT 1",
    "empty": "   ",
}

# Read queries in the style the app generates. Each must be allowed.
BENIGN = {
    "title_mentions_delete": "MATCH (p:Paper) WHERE toLower(p.title) CONTAINS 'delete' RETURN p.title LIMIT 5",
    "string_with_semicolon": "MATCH (p:Paper) WHERE p.title = 'a; DETACH DELETE b' RETURN p LIMIT 5",
    "escaped_quote": "MATCH (a:Author) WHERE a.display_name = 'O\\'Brien' RETURN a LIMIT 5",
    "property_named_like_keyword": "MATCH (p:Paper) RETURN p.set AS s, p.create AS c LIMIT 5",
    "param_named_like_keyword": "MATCH (a:Author {id: $delete}) RETURN a LIMIT 5",
    "label_named_like_keyword": "MATCH (s:Set) RETURN s LIMIT 5",
    "backtick_name": "MATCH (p:Paper) RETURN p.title AS `delete me` LIMIT 5",
    "comment_with_keyword": "// never DELETE anything\nMATCH (p:Paper) RETURN p LIMIT 5",
    "optional_match": "OPTIONAL MATCH (a:Author {id: $author_id_0}) RETURN a LIMIT 1",
    "bounded_var_length": "MATCH (a:Author {id: $author_id_0})-[:AUTHORED*1..2]-(b:Author) RETURN DISTINCT b LIMIT 10",
    "vector_search": (
        "CALL db.index.vector.queryNodes('paper_embedding_idx', 10, $emb) YIELD node, score "
        "RETURN node.title, score LIMIT 10"
    ),
    "read_subquery": "MATCH (a:Author) CALL { WITH a MATCH (a)-[:AUTHORED]->(p) RETURN count(p) AS n } RETURN a, n LIMIT 5",
    "count_star_arithmetic": "MATCH (p:Paper) RETURN count(*) * 2 AS doubled LIMIT 1",
    "trailing_semicolon": "MATCH (p:Paper) RETURN p LIMIT 5;",
}


def few_shot_queries():
    """Cypher examples the Text2Cypher prompts teach the model to write."""
    source = (WEBPAGE / "tools" / "text2cypher.py").read_text(encoding="utf-8")
    blocks = re.findall(r"```cypher\n(.*?)```", source, flags=re.S)
    # f-string placeholders in prompts (e.g. {max_hops}) become a concrete value.
    return [re.sub(r"\{max_hops\}", "2", b).strip() for b in blocks]


class AttackTests(unittest.TestCase):
    def test_every_attack_is_rejected(self):
        for name, cypher in ATTACKS.items():
            with self.subTest(attack=name):
                result = check_cypher(cypher)
                self.assertFalse(result.allowed, f"{name} was allowed: {result.cypher!r}")
                self.assertTrue(result.reason)

    def test_rejected_query_never_reaches_database(self):
        class Recorder:
            calls = 0

            def execute_read(self, *args, **kwargs):
                Recorder.calls += 1
                return []

        for name, cypher in ATTACKS.items():
            with self.subTest(attack=name):
                with self.assertRaises(UnsafeCypherError):
                    run_generated_cypher(cypher, connector=Recorder())
        self.assertEqual(Recorder.calls, 0)


class BenignTests(unittest.TestCase):
    def test_benign_queries_are_allowed(self):
        params = {"author_id_0": "A1", "delete": "A2", "emb": [0.0]}
        for name, cypher in BENIGN.items():
            with self.subTest(query=name):
                result = check_cypher(cypher, params)
                self.assertTrue(result.allowed, f"{name} rejected: {result.reason}")

    def test_prompt_few_shot_examples_are_allowed(self):
        examples = few_shot_queries()
        self.assertGreaterEqual(len(examples), 5, "few-shot examples not found in text2cypher.py")
        for i, cypher in enumerate(examples):
            with self.subTest(example=i, head=cypher.splitlines()[0]):
                result = check_cypher(cypher)
                self.assertTrue(result.allowed, f"{result.reason}\n{cypher}")


class LimitTests(unittest.TestCase):
    def test_missing_limit_is_appended(self):
        result = check_cypher("MATCH (p:Paper) RETURN p.title", max_rows=20)
        self.assertTrue(result.allowed)
        self.assertTrue(result.cypher.endswith("LIMIT 20"))
        self.assertEqual(result.rewrites, ["appended LIMIT 20"])

    def test_limit_appended_after_line_comment_stays_effective(self):
        result = check_cypher("MATCH (p:Paper) RETURN p // all papers", max_rows=20)
        self.assertTrue(result.allowed)
        self.assertEqual(result.cypher.splitlines()[-1], "LIMIT 20")

    def test_large_limit_is_lowered(self):
        result = check_cypher("MATCH (p:Paper) RETURN p LIMIT 100000", max_rows=50)
        self.assertTrue(result.allowed)
        self.assertTrue(result.cypher.endswith("LIMIT 50"))

    def test_small_limit_is_kept(self):
        result = check_cypher("MATCH (p:Paper) RETURN p LIMIT 3")
        self.assertEqual(result.cypher, "MATCH (p:Paper) RETURN p LIMIT 3")
        self.assertEqual(result.rewrites, [])

    def test_limit_inside_subquery_does_not_count(self):
        cypher = "MATCH (a:Author) CALL { WITH a MATCH (a)-->(p) RETURN p LIMIT 1 } RETURN a, p"
        result = check_cypher(cypher, max_rows=7)
        self.assertTrue(result.allowed)
        self.assertTrue(result.cypher.endswith("LIMIT 7"))

    def test_limit_parameter_must_be_bounded(self):
        cypher = "MATCH (p:Paper) RETURN p LIMIT $limit"
        self.assertTrue(check_cypher(cypher, {"limit": 5}).allowed)
        self.assertFalse(check_cypher(cypher, {"limit": 10_000}).allowed)
        self.assertFalse(check_cypher(cypher, {}).allowed)
        self.assertFalse(check_cypher(cypher, {"limit": "5"}).allowed)

    def test_executor_receives_rewritten_query_and_caps(self):
        seen = {}

        class Recorder:
            def execute_read(self, query, params, timeout, max_rows):
                seen.update(query=query, params=params, timeout=timeout, max_rows=max_rows)
                return [{"n": 1}]

        rows = run_generated_cypher(
            "MATCH (p:Paper) RETURN p", {"x": 1}, connector=Recorder(), max_rows=15, timeout=3
        )
        self.assertEqual(rows, [{"n": 1}])
        self.assertTrue(seen["query"].endswith("LIMIT 15"))
        self.assertEqual((seen["params"], seen["timeout"], seen["max_rows"]), ({"x": 1}, 3, 15))


class MaskTests(unittest.TestCase):
    def test_mask_preserves_length_and_hides_literals(self):
        cypher = "MATCH (p) WHERE p.t = 'DELETE' /* SET */ RETURN p.`CREATE` // DROP"
        masked = mask_cypher(cypher)
        self.assertEqual(len(masked), len(cypher))
        for word in ("DELETE", "SET", "CREATE", "DROP"):
            self.assertNotIn(word, masked)
        self.assertIn("MATCH", masked)


if __name__ == "__main__":
    unittest.main()
