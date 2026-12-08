from neo4j import GraphDatabase, READ_ACCESS, unit_of_work
from typing import List, Dict, Any, Optional
import os

class Neo4jConnector:
    """Neo4j database connection manager"""

    def __init__(self):
        self.uri = os.getenv("NEO4J_URI")
        self.user = os.getenv("NEO4J_USER", "neo4j")
        self.password = os.getenv("NEO4J_PASSWORD")
        self.driver = None

    def connect(self):
        """Establish database connection"""
        if not self.uri or not self.password:
            raise RuntimeError("Set NEO4J_URI and NEO4J_PASSWORD in the environment")
        if not self.driver:
            self.driver = GraphDatabase.driver(
                self.uri,
                auth=(self.user, self.password)
            )
        return self.driver

    def execute_query(self, query: str, params: Dict[str, Any] = None) -> List[Dict]:
        """Execute Cypher query and return results"""
        driver = self.connect()
        with driver.session(database=os.getenv("NEO4J_DATABASE", "neo4j")) as session:
            result = session.run(query, params or {})
            return [record.data() for record in result]

    def execute_read(
        self,
        query: str,
        params: Dict[str, Any] = None,
        timeout: float = 10.0,
        max_rows: Optional[int] = None,
    ) -> List[Dict]:
        """Run a query in a READ transaction with a timeout and a row cap.

        Neo4j rejects any write attempted in a read transaction, so this is the
        execution path for untrusted (LLM-generated) Cypher. Stops reading after
        ``max_rows`` records.
        """
        driver = self.connect()

        @unit_of_work(timeout=timeout)
        def _work(tx):
            rows = []
            for record in tx.run(query, params or {}):
                rows.append(record.data())
                if max_rows is not None and len(rows) >= max_rows:
                    break
            return rows

        with driver.session(
            database=os.getenv("NEO4J_DATABASE", "neo4j"),
            default_access_mode=READ_ACCESS,
        ) as session:
            return session.execute_read(_work)

    def close(self):
        """Close connection"""
        if self.driver:
            self.driver.close()

# Global singleton
neo4j_connector = Neo4jConnector()


def get_neo4j_driver():
    """
    获取 Neo4j driver 实例（用于 semantic_search 等需要直接使用 session 的场景）
    """
    return neo4j_connector.connect()
