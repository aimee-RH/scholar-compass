"""Database-level checks for Neo4jConnector.execute_read.

These bypass the static guard on purpose: they show that Neo4j itself refuses
writes inside the read transaction, enforces the timeout and that the row cap
holds. Run against a disposable database only:

    NEO4J_TEST_URI=bolt://localhost:7697 NEO4J_TEST_PASSWORD=... \
        python -m unittest tests.test_neo4j_read_only

Skipped when NEO4J_TEST_URI is not set. NEO4J_URI is deliberately not used so
the tests never run against the application graph by accident.
"""

import os
import unittest
import uuid

TEST_URI = os.getenv("NEO4J_TEST_URI")


@unittest.skipUnless(TEST_URI, "set NEO4J_TEST_URI to a disposable Neo4j instance")
class ReadOnlyExecutionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from neo4j import GraphDatabase
        from tools.neo4j_connector import Neo4jConnector

        user = os.getenv("NEO4J_TEST_USER", "neo4j")
        password = os.environ["NEO4J_TEST_PASSWORD"]
        cls.connector = Neo4jConnector()
        cls.connector.driver = GraphDatabase.driver(TEST_URI, auth=(user, password))
        cls.connector.uri, cls.connector.password = TEST_URI, password
        cls.label = f"GuardProbe_{uuid.uuid4().hex[:8]}"

    @classmethod
    def tearDownClass(cls):
        cls.connector.execute_query(f"MATCH (n:{cls.label}) DETACH DELETE n")
        cls.connector.close()

    def probe_count(self):
        rows = self.connector.execute_query(f"MATCH (n:{self.label}) RETURN count(n) AS n")
        return rows[0]["n"]

    def test_database_rejects_writes_in_read_transaction(self):
        from neo4j.exceptions import Neo4jError

        writes = [
            f"CREATE (n:{self.label}) RETURN n",
            f"MERGE (n:{self.label} {{k: 1}}) RETURN n",
            f"CALL {{ CREATE (n:{self.label}) }} RETURN 1",
        ]
        for query in writes:
            with self.subTest(query=query):
                with self.assertRaises(Neo4jError) as caught:
                    self.connector.execute_read(query)
                self.assertIn("AccessMode", caught.exception.code or "")
        self.assertEqual(self.probe_count(), 0)

    def test_existing_data_cannot_be_modified(self):
        from neo4j.exceptions import Neo4jError

        self.connector.execute_query(f"CREATE (:{self.label} {{name: 'kept'}})")
        try:
            for query in (
                f"MATCH (n:{self.label}) SET n.name = 'changed' RETURN n",
                f"MATCH (n:{self.label}) DETACH DELETE n",
            ):
                with self.subTest(query=query):
                    with self.assertRaises(Neo4jError):
                        self.connector.execute_read(query)
            rows = self.connector.execute_query(f"MATCH (n:{self.label}) RETURN n.name AS name")
            self.assertEqual(rows, [{"name": "kept"}])
        finally:
            self.connector.execute_query(f"MATCH (n:{self.label}) DETACH DELETE n")

    def test_row_cap(self):
        rows = self.connector.execute_read("UNWIND range(1, 1000) AS x RETURN x", max_rows=5)
        self.assertEqual([r["x"] for r in rows], [1, 2, 3, 4, 5])

    def test_timeout_stops_expensive_query(self):
        from neo4j.exceptions import Neo4jError

        with self.assertRaises(Neo4jError) as caught:
            self.connector.execute_read(
                "UNWIND range(1, 500000000) AS x WITH x WHERE x < 0 RETURN count(x) AS n",
                timeout=0.5,
            )
        self.assertIn("Timed", caught.exception.code or "")


if __name__ == "__main__":
    unittest.main()
