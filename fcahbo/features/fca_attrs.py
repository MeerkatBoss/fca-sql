"""Planning-time FCA attribute builders.

Ported from notebooks 06 and 07. Attributes describe the query SQL, the
default plan shape, the hint mask and the interaction between the hint
mask and the default plan. None of them use measured latencies, so a
candidate can be scored before it runs.

Attribute groups (kept for provenance, not used at runtime):

  G1   tables and self-joins from the SQL (or the default plan for TPC-H)
  G2   join count, join edges and join-graph shape
  G3   filters per table and filter count
  G4   default-plan operators, scans and root join
  G5   index nested loops, left-deep shape, join depth, exchanges
  G6   estimated-rows and cost magnitude buckets
  G7   disabled operators from the hint mask
  G7g  derived hint-mask patterns (counts, remaining operators, INL)
  G7x  hint-mask x default-plan interactions
"""

import re
from collections import Counter
from collections.abc import Iterable
from pathlib import Path

import pandas as pd
import sqlglot
from sqlglot import expressions as exp

# Operator abbreviations used by plan attributes, bit 6 ... bit 0 of a
# hint mask, matching the PostgreSQL extension's planner switch order.
OPS = ("NL", "MJ", "HJ", "Bmp", "IdxOnly", "Idx", "Seq")

JOINS = ("NL", "MJ", "HJ")
SCANS = ("Bmp", "IdxOnly", "Idx", "Seq")
INDEX = ("Bmp", "IdxOnly", "Idx")

SCAN_NODES = {
    "Seq Scan": "Seq",
    "Index Scan": "Idx",
    "Index Only Scan": "IdxOnly",
    "Bitmap Heap Scan": "Bmp",
}

JOIN_NODES = {
    "Nested Loop": "NL",
    "Hash Join": "HJ",
    "Merge Join": "MJ",
}

FAMILY_PATTERN = re.compile(r"^(?:q\d+_)?(\d+)[a-z]")

_STREAMING_PATTERN = re.compile(r"Streaming\(type: (.+?) dop")


def off_set(mask: int) -> frozenset[str]:
    """Operators disabled by a hint mask, in OPS order bits 6 ... 0."""
    return frozenset(
        op for i, op in enumerate(OPS) if (mask >> (6 - i)) & 1
    )


def hint_attrs(mask: int) -> frozenset[str]:
    """Attributes of a hint mask alone (groups G7 and G7g)."""
    off = off_set(mask)
    attrs: set[str] = {f"off:{op}" for op in off}

    n_joins = len(off & set(JOINS))
    n_scans = len(off & set(SCANS))

    for k in (1, 2, 3):
        if n_joins >= k:
            attrs.add(f"off_joins≥{k}")
    for k in (1, 2, 3, 4):
        if n_scans >= k:
            attrs.add(f"off_scans≥{k}")
    for k in (2, 3, 4, 5, 6):
        if len(off) >= k:
            attrs.add(f"off_total≥{k}")

    if n_joins and not n_scans:
        attrs.add("only_join_hints")
    if n_scans and not n_joins:
        attrs.add("only_scan_hints")

    joins_left = [op for op in JOINS if op not in off]
    scans_left = [op for op in SCANS if op not in off]

    if len(joins_left) <= 1:
        attrs.add(
            f"joins_left={joins_left[0] if joins_left else 'none'}"
        )
    if len(scans_left) <= 1:
        attrs.add(
            f"scans_left={scans_left[0] if scans_left else 'none'}"
        )

    if {"Idx", "IdxOnly"} <= off:
        attrs.add("off:Idx+IdxOnly")
    if set(INDEX) <= off:
        attrs.add("off:all_index")
    if off & set(INDEX):
        attrs.add("off:any_index")
    if {"HJ", "MJ"} <= off:
        attrs.add("off:HJ+MJ")
    if "NL" in off or set(INDEX) <= off:
        attrs.add("INL_blocked")

    return frozenset(attrs)


def plan_nodes(plan: dict):
    """Yield every node of an EXPLAIN plan tree, root first."""
    yield plan
    for child in plan.get("Plans", []):
        yield from plan_nodes(child)


def plan_tables(plan: dict) -> set[str]:
    """Relation names scanned anywhere in the plan."""
    return {
        node["Relation Name"]
        for node in plan_nodes(plan)
        if "Relation Name" in node
    }


def _normalized_op(node_type: str) -> str | None:
    if node_type.startswith("Streaming"):
        return "Streaming"
    if node_type == "Bitmap Index Scan":
        # Folded into its Bitmap Heap Scan parent.
        return None
    return {**SCAN_NODES, **JOIN_NODES}.get(node_type, node_type)


def _node_aliases(node: dict) -> set[str]:
    return {
        child["Alias"]
        for child in plan_nodes(node)
        if "Alias" in child
    }


def _inl_inner(node: dict) -> dict | None:
    """Inner scan node of an index nested loop, else None.

    An index nested loop has an Index Cond that refers to an outer alias.
    """
    children = node.get("Plans", [])
    if (
        len(children) < 2
        or children[1]["Node Type"]
        not in ("Index Scan", "Index Only Scan", "Bitmap Heap Scan")
    ):
        return None

    inner = children[1]
    conditions = " ".join(
        [inner.get("Index Cond", "")]
        + [
            grandchild.get("Index Cond", "")
            for grandchild in inner.get("Plans", [])
        ]
    )
    outer_aliases = _node_aliases(children[0])
    refers_to_outer = any(
        re.search(
            r"\b" + re.escape(alias) + r"\.",
            conditions,
        )
        for alias in outer_aliases
    )
    return inner if refers_to_outer else None


def plan_info(root: dict) -> dict:
    """Summarize a default EXPLAIN plan for the cross attributes.

    Returns operator counts, scan and INL sets, exchange types, join
    depth, left-deep flag, root join and estimate magnitudes.
    """
    ops: Counter = Counter()
    scans: set[tuple[str, str]] = set()
    inl: set[str] = set()
    exch: set[str] = set()

    state = {
        "join_depth": 0,
        "left_deep": True,
        "root_join": None,
        "nl_outer": [],
        "join_est": [],
        "scan_est": [],
    }

    def visit(node: dict, join_depth: int) -> None:
        node_type = node["Node Type"]
        op = _normalized_op(node_type)
        if op:
            ops[op] += 1

        if node_type.startswith("Streaming"):
            exch.add(_STREAMING_PATTERN.match(node_type).group(1))

        if node_type in SCAN_NODES:
            scans.add((SCAN_NODES[node_type], node["Relation Name"]))
            state["scan_est"].append(node["Plan Rows"])

        if node_type in JOIN_NODES:
            join_depth += 1
            state["join_depth"] = max(state["join_depth"], join_depth)
            state["join_est"].append(node["Plan Rows"])
            if state["root_join"] is None:
                state["root_join"] = JOIN_NODES[node_type]

            children = node["Plans"]
            if len(children) > 1 and any(
                child["Node Type"] in JOIN_NODES
                for child in plan_nodes(children[1])
            ):
                state["left_deep"] = False

            if node_type == "Nested Loop":
                state["nl_outer"].append(children[0]["Plan Rows"])
                inner = _inl_inner(node)
                if inner is not None:
                    inl.add(inner["Relation Name"])

        for child in node.get("Plans", []):
            visit(child, join_depth)

    visit(root, 0)

    return {
        "ops": ops,
        "scans": scans,
        "inl": inl,
        "exch": exch,
        "join_depth": state["join_depth"],
        "left_deep": state["left_deep"],
        "root_join": state["root_join"],
        "cost": root["Total Cost"],
        "max_join_est": max(state["join_est"], default=0),
        "nl_outer_est": max(state["nl_outer"], default=0),
        "max_scan_est": max(state["scan_est"], default=0),
    }


def plan_attrs(info: dict) -> frozenset[str]:
    """Attributes of a default plan (groups G4, G5 and G6)."""
    attrs: set[str] = set()

    for op in info["ops"]:
        attrs.add(f"def:op={op}")
    for op, relation in info["scans"]:
        attrs.add(f"def:{op}({relation})")
    if info["root_join"]:
        attrs.add(f"def:root_join={info['root_join']}")

    for op in JOIN_NODES.values():
        for k in (2, 4, 8):
            if info["ops"][op] >= k:
                attrs.add(f"def:#{op}≥{k}")

    for relation in info["inl"]:
        attrs.add(f"def:INL({relation})")
    for k in (1, 2, 4, 6):
        if len(info["inl"]) >= k:
            attrs.add(f"def:#INL≥{k}")

    if info["left_deep"]:
        attrs.add("def:left_deep")
    for k in (2, 4, 6, 8, 10):
        if info["join_depth"] >= k:
            attrs.add(f"def:join_depth≥{k}")

    for exchange in info["exch"]:
        attrs.add(f"def:exchange={exchange}")

    for name in ("max_join_est", "nl_outer_est", "max_scan_est"):
        for k in range(2, 8):
            if info[name] >= 10 ** k:
                attrs.add(f"def:{name}≥1e{k}")
    for k in range(3, 9):
        if info["cost"] >= 10 ** k:
            attrs.add(f"def:cost≥1e{k}")

    return frozenset(attrs)


def cross_attrs(info: dict, mask: int) -> frozenset[str]:
    """Hint-mask x default-plan interactions (group G7x).

    ``info`` is the :func:`plan_info` of the *default* plan; the mask
    describes which of its operators the candidate disables.
    """
    off = off_set(mask)
    used = {op for op in OPS if info["ops"].get(op, 0) > 0}
    hit = used & off
    attrs: set[str] = set()

    for k in (1, 2, 3):
        if len(hit) >= k:
            attrs.add(f"x:def_ops_off≥{k}")
    if not hit:
        attrs.add("x:no_def_op_off")

    if info["root_join"] in off:
        attrs.add("x:root_join_off")

    join_counts = {op: info["ops"].get(op, 0) for op in JOINS}
    main_join = max(join_counts, key=join_counts.get)
    if join_counts[main_join] > 0 and main_join in off:
        attrs.add("x:main_join_off")

    if used & set(JOINS) and used & set(JOINS) <= off:
        attrs.add("x:all_def_joins_off")
    if used & set(SCANS) and used & set(SCANS) <= off:
        attrs.add("x:all_def_scans_off")

    if info["inl"] and (
        "NL" in off or {"Idx", "IdxOnly"} <= off
    ):
        attrs.add("x:def_INL_broken")

    return frozenset(attrs)


def family(benchmark: str, query: str) -> str:
    """Logical query family shared by template variants.

    Every TPC-H query is its own family; JOB and SQ templates share the
    family given by their numeric suffix or prefix.
    """
    if benchmark == "TPCH":
        return "T" + query

    match = FAMILY_PATTERN.match(query)
    if match is None:
        raise ValueError(
            f"Cannot derive family for {benchmark} query {query!r}"
        )
    return "I" + match.group(1)


def table_attrs(tables: Iterable[str]) -> frozenset[str]:
    """Group G1 attributes from a table set (TPC-H SQL fallback)."""
    tables = set(tables)
    attrs: set[str] = {f"tbl:{table}" for table in tables}
    for k in (4, 6, 8, 10, 12, 14):
        if len(tables) >= k:
            attrs.add(f"tables≥{k}")
    return frozenset(attrs)


def _conjuncts(expression):
    if isinstance(expression, exp.And):
        return (
            _conjuncts(expression.left)
            + _conjuncts(expression.right)
        )
    if (
        isinstance(expression, exp.Paren)
        and isinstance(expression.this, exp.And)
    ):
        return _conjuncts(expression.this)
    return [expression]


def _strip_parens(expression):
    while isinstance(expression, exp.Paren):
        expression = expression.this
    return expression


def _filter_type(expression) -> str:
    expression = _strip_parens(expression)
    negated = bool(expression.args.get("negate"))

    if isinstance(expression, exp.Or):
        return "OR"
    if isinstance(expression, exp.Not):
        return {
            exp.Like: "NOT LIKE",
            exp.ILike: "NOT LIKE",
            exp.In: "NOT IN",
            exp.Is: "IS NOT NULL",
            exp.Between: "range",
        }.get(type(_strip_parens(expression.this)), "NOT")
    if isinstance(expression, (exp.Like, exp.ILike)):
        return "NOT LIKE" if negated else "LIKE"
    if isinstance(expression, exp.In):
        return "NOT IN" if negated else "IN"
    if isinstance(expression, exp.Is):
        return "IS NOT NULL" if negated else "IS NULL"
    if isinstance(expression, exp.RegexpLike):
        return "regex"
    if isinstance(expression, exp.EQ):
        return "eq"
    if isinstance(expression, exp.NEQ):
        return "neq"
    if isinstance(
        expression,
        (exp.GT, exp.GTE, exp.LT, exp.LTE, exp.Between),
    ):
        return "range"
    return type(expression).__name__


def parse_sql(sql: str):
    """Split a WHERE clause into alias->table map, joins and filters.

    Returns ``(aliases, joins, filters)`` where ``aliases`` maps SQL
    aliases to table names, ``joins`` lists alias pairs joined by an
    equality and ``filters`` lists ``(alias, type)`` pairs. Filters that
    span two aliases without being a join use the ``"?"`` alias.
    """
    tree = sqlglot.parse_one(sql, read="postgres")
    aliases = {
        table.alias_or_name: table.name
        for table in tree.find_all(exp.Table)
    }

    joins: list[tuple[str, str]] = []
    filters: list[tuple[str, str]] = []

    where = tree.args.get("where")
    if where is None:
        return aliases, joins, filters

    for conjunct in _conjuncts(where.this):
        condition = _strip_parens(conjunct)
        tables = {
            column.table
            for column in condition.find_all(exp.Column)
        }
        if (
            isinstance(condition, exp.EQ)
            and isinstance(condition.left, exp.Column)
            and isinstance(condition.right, exp.Column)
            and condition.left.table != condition.right.table
        ):
            joins.append((condition.left.table, condition.right.table))
        elif len(tables) == 1:
            filters.append((tables.pop(), _filter_type(condition)))
        else:
            filters.append(("?", "multi:" + _filter_type(condition)))

    return aliases, joins, filters


def _connected_components(nodes, edges) -> int:
    parent = {node: node for node in nodes}

    def find(node):
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    for left, right in edges:
        a, b = find(left), find(right)
        if a != b:
            parent[a] = b

    return len({find(node) for node in nodes})


def sql_attrs(sql: str) -> frozenset[str]:
    """Query-shape attributes from the SQL text (groups G1, G2, G3)."""
    aliases, joins, filters = parse_sql(sql)
    attrs: set[str] = set()

    tables = Counter(aliases.values())
    for table in tables:
        attrs.add(f"tbl:{table}")
    if max(tables.values()) > 1:
        attrs.add("tbl:self_join")
    for k in (4, 6, 8, 10, 12, 14):
        if len(aliases) >= k:
            attrs.add(f"tables≥{k}")

    edges = {tuple(sorted(edge)) for edge in joins}
    for k in (2, 4, 6, 8, 12, 16):
        if len(edges) >= k:
            attrs.add(f"joins≥{k}")

    for left, right in edges:
        attrs.add(
            "join:"
            + "–".join(sorted((aliases[left], aliases[right])))
        )

    join_nodes = {alias for edge in edges for alias in edge}
    if edges:
        components = _connected_components(join_nodes, edges)
        if len(edges) > len(join_nodes) - components:
            attrs.add("join_graph:cyclic")
        degrees: Counter = Counter()
        for left, right in edges:
            degrees[left] += 1
            degrees[right] += 1
        if max(degrees.values()) >= 4:
            attrs.add("join_graph:hub_deg≥4")

    for alias, kind in filters:
        if alias in aliases:
            attrs.add(f"{aliases[alias]}:{kind}")
    for k in (2, 4, 6, 8):
        if len(filters) >= k:
            attrs.add(f"filters≥{k}")

    return frozenset(attrs)


def load_sql_attributes(
    root: str | Path = "datasets/hbo_bench",
) -> dict[tuple[str, str], frozenset[str]]:
    """G1-G3 attributes per (benchmark, query) from the SQL dump.

    Only JOB and SQ queries have SQL in the release; TPC-H callers must
    use :func:`table_attrs` on the default plan instead.
    """
    frame = pd.read_csv(Path(root) / "hbo_queries_sql.csv")
    attributes: dict[tuple[str, str], frozenset[str]] = {}
    for benchmark, query, sql in frame.itertuples(index=False):
        attributes[(benchmark, query)] = sql_attrs(sql)
    return attributes