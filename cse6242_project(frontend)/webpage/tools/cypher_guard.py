"""
Guard for LLM-generated Cypher.

Text2Cypher output is untrusted: a prompt injection in the user's question, or an
ordinary model mistake, can produce a query that writes to the graph, calls an
admin procedure, loads remote data or scans the whole graph. This module applies
two independent layers before such a query reaches Neo4j:

1. ``check_cypher`` statically rejects anything that is not a single read query
   and bounds its cost (final LIMIT, variable-length path depth, query length).
   Keyword checks run on a masked copy of the query in which string literals,
   comments and backtick identifiers are blanked out, so a paper title containing
   "delete" is allowed while ``/* */ DETACH DELETE`` is not.
2. ``run_generated_cypher`` executes the checked query in a READ transaction with
   a timeout and a row cap. Neo4j itself refuses writes in a read transaction, so
   a query that slips past the static check still cannot change data.

The module has no third-party imports so the checks can be unit-tested without
Neo4j or an LLM.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

logger = logging.getLogger(__name__)

DEFAULT_MAX_ROWS = 50
DEFAULT_TIMEOUT_SECONDS = 10.0
MAX_QUERY_CHARS = 4000
MAX_PATH_HOPS = 3

# Clauses and keywords that are never needed for read-only graph questions.
FORBIDDEN_KEYWORDS = (
    "CREATE", "MERGE", "DELETE", "DETACH", "SET", "REMOVE", "DROP", "FOREACH",
    "LOAD", "ALTER", "RENAME", "GRANT", "DENY", "REVOKE", "TERMINATE", "USE",
    "SHOW", "START", "STOP", "ENABLE", "TRANSACTIONS",
)

# Procedures the application legitimately calls; everything else is refused.
ALLOWED_PROCEDURES = frozenset({
    "db.index.vector.querynodes",
    "db.index.fulltext.querynodes",
})

READ_START_KEYWORDS = ("MATCH", "OPTIONAL", "WITH", "UNWIND", "RETURN", "CALL")


class UnsafeCypherError(ValueError):
    """Raised when generated Cypher is rejected before execution."""


@dataclass
class GuardResult:
    allowed: bool
    cypher: str
    reason: Optional[str] = None
    rewrites: List[str] = field(default_factory=list)


def mask_cypher(cypher: str) -> str:
    """Return a same-length copy with literals, comments and quoted names blanked.

    Positions are preserved so a match in the masked text can be applied to the
    original. Unterminated literals or comments raise ``UnsafeCypherError``,
    because the rest of the query cannot be classified reliably.
    """
    out = list(cypher)
    i, n = 0, len(cypher)
    while i < n:
        ch = cypher[i]
        if ch in ("'", '"', "`"):
            j = i + 1
            while j < n:
                if cypher[j] == "\\" and ch != "`":
                    j += 2
                    continue
                if cypher[j] == ch:
                    if ch == "`" and j + 1 < n and cypher[j + 1] == "`":
                        j += 2  # escaped backtick inside a quoted name
                        continue
                    break
                j += 1
            if j >= n:
                raise UnsafeCypherError("unterminated string or quoted identifier")
            for k in range(i + 1, j):
                out[k] = "x" if ch == "`" else " "
            i = j + 1
        elif cypher.startswith("//", i):
            j = cypher.find("\n", i)
            j = n if j == -1 else j
            for k in range(i, j):
                out[k] = " "
            i = j
        elif cypher.startswith("/*", i):
            j = cypher.find("*/", i + 2)
            if j == -1:
                raise UnsafeCypherError("unterminated block comment")
            for k in range(i, j + 2):
                out[k] = " " if cypher[k] != "\n" else "\n"
            i = j + 2
        else:
            i += 1
    return "".join(out)


_WORD = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
_TRAILING_LIMIT = re.compile(r"\bLIMIT\s+(\d+|\$[A-Za-z_][A-Za-z0-9_]*)\s*$", re.IGNORECASE)
_REL_PATTERN = re.compile(r"-\s*\[([^\]]*)\]")
_VAR_LENGTH = re.compile(r"\*\s*(\d*)\s*(?:(\.\.)\s*(\d*))?")
# Quantified path patterns (Neo4j 5.9+): ((a)-[:R]->(b)){1,3}, -[:R]->{2}
_QPP_BRACES = re.compile(r"[\)\]>-]\s*\{\s*(\d*)\s*(,)?\s*(\d*)\s*\}")
# Unbounded shorthands: -[:R]->+ , ((a)-->(b))* (
_QPP_UNBOUNDED = re.compile(r"\]\s*-\s*>?\s*[+*]|\)\s*[+*]\s*\(")


def _keyword_tokens(masked: str):
    """Yield (upper_word, start) for bare words that can be Cypher keywords.

    Words used as property keys (``p.set``), parameters (``$create``), labels or
    relationship types (``:Set``) are skipped.
    """
    for m in _WORD.finditer(masked):
        start = m.start()
        prev = masked[start - 1] if start > 0 else ""
        if prev in (".", "$", ":"):
            continue
        yield m.group(0).upper(), start


def _procedure_after_call(masked: str, end: int) -> Optional[str]:
    """Return the dotted procedure name after CALL, or None for a subquery."""
    rest = masked[end:].lstrip()
    if rest.startswith("{") or rest.startswith("("):
        return None
    m = re.match(r"[A-Za-z_][A-Za-z0-9_]*(?:\s*\.\s*[A-Za-z_][A-Za-z0-9_]*)*", rest)
    return re.sub(r"\s+", "", m.group(0)) if m else ""


def check_cypher(
    cypher: str,
    params: Optional[Dict[str, Any]] = None,
    max_rows: int = DEFAULT_MAX_ROWS,
) -> GuardResult:
    """Decide whether generated Cypher may run, and bound its result size.

    Returns a ``GuardResult``. When allowed, ``result.cypher`` is the query to
    execute: a missing final LIMIT is appended and a larger literal LIMIT is
    lowered to ``max_rows``; each change is listed in ``result.rewrites``.
    """
    def reject(reason: str) -> GuardResult:
        return GuardResult(False, cypher or "", reason)

    if not cypher or not cypher.strip():
        return reject("empty query")
    text = cypher.strip()
    if len(text) > MAX_QUERY_CHARS:
        return reject(f"query longer than {MAX_QUERY_CHARS} characters")

    try:
        masked = mask_cypher(text)
    except UnsafeCypherError as exc:
        return reject(str(exc))

    # A single statement only; one trailing semicolon is tolerated and removed.
    stripped_masked = masked.rstrip()
    if stripped_masked.endswith(";"):
        cut = len(stripped_masked) - 1
        text, masked = text[:cut].rstrip(), masked[:cut].rstrip()
    if ";" in masked:
        return reject("multiple statements are not allowed")

    tokens = list(_keyword_tokens(masked))
    if not tokens or tokens[0][0] not in READ_START_KEYWORDS:
        return reject("query must start with MATCH, OPTIONAL MATCH, WITH, UNWIND, RETURN or CALL")

    for word, start in tokens:
        if word in FORBIDDEN_KEYWORDS:
            return reject(f"{word} is not allowed in read-only queries")
        if word == "UNION":
            return reject("UNION is not supported; ask one question per query")
        if word == "CALL":
            procedure = _procedure_after_call(masked, start + len(word))
            if procedure is not None and procedure.lower() not in ALLOWED_PROCEDURES:
                return reject(f"procedure {procedure or '(unknown)'} is not allowed")

    for rel in _REL_PATTERN.finditer(masked):
        star = _VAR_LENGTH.search(rel.group(1))
        if not star:
            continue
        low, dots, high = star.group(1), star.group(2), star.group(3)
        bound = (int(high) if high else None) if dots else (int(low) if low else None)
        if bound is None:
            return reject(f"variable-length paths need an upper bound of at most {MAX_PATH_HOPS} hops")
        if bound > MAX_PATH_HOPS:
            return reject(f"variable-length paths are limited to {MAX_PATH_HOPS} hops")

    for q in _QPP_BRACES.finditer(masked):
        low, comma, high = q.group(1), q.group(2), q.group(3)
        bound = (int(high) if high else None) if comma else (int(low) if low else None)
        if bound is None or bound > MAX_PATH_HOPS:
            return reject(f"quantified paths are limited to {MAX_PATH_HOPS} repetitions")
    if _QPP_UNBOUNDED.search(masked):
        return reject("unbounded quantified paths are not allowed")

    rewrites: List[str] = []
    limit = _TRAILING_LIMIT.search(masked)
    if limit is None:
        text = f"{text}\nLIMIT {max_rows}"
        rewrites.append(f"appended LIMIT {max_rows}")
    else:
        value = limit.group(1)
        if value.startswith("$"):
            bound_value = (params or {}).get(value[1:])
            if not isinstance(bound_value, int) or isinstance(bound_value, bool):
                return reject(f"LIMIT parameter {value} must be bound to an integer")
            if bound_value > max_rows:
                return reject(f"LIMIT parameter {value}={bound_value} exceeds {max_rows}")
        elif int(value) > max_rows:
            text = text[: limit.start(1)] + str(max_rows) + text[limit.end(1):]
            rewrites.append(f"lowered LIMIT {value} to {max_rows}")

    return GuardResult(True, text, None, rewrites)


def run_generated_cypher(
    cypher: str,
    params: Optional[Dict[str, Any]] = None,
    *,
    connector: Any = None,
    max_rows: int = DEFAULT_MAX_ROWS,
    timeout: float = DEFAULT_TIMEOUT_SECONDS,
) -> List[Dict[str, Any]]:
    """Check LLM-generated Cypher, then run it in a read transaction.

    Raises ``UnsafeCypherError`` without touching the database when the query
    is rejected.
    """
    result = check_cypher(cypher, params, max_rows=max_rows)
    if not result.allowed:
        logger.warning("[cypher_guard] Rejected generated Cypher: %s | %s",
                       result.reason, (cypher or "")[:300])
        raise UnsafeCypherError(result.reason)
    if result.rewrites:
        logger.info("[cypher_guard] %s", "; ".join(result.rewrites))

    if connector is None:
        from tools.neo4j_connector import neo4j_connector as connector
    return connector.execute_read(result.cypher, params, timeout=timeout, max_rows=max_rows)
