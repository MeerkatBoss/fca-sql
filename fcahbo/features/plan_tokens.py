"""Planning-time categorical tokens for hinted plan trees."""

from collections.abc import Iterable


DEPTH_THRESHOLDS = (2, 4, 6, 8, 12)
NODE_COUNT_THRESHOLDS = (2, 4, 8, 16, 32)

CONDITION_FIELDS = (
    "Index Cond",
    "Filter",
    "Join Filter",
    "Hash Cond",
    "Merge Cond",
)


def plan_tokens(plan: dict) -> frozenset[str]:
    tokens: set[str] = set()
    node_count = 0
    max_depth = 0

    def visit(
        node: dict,
        parent_operator: str | None,
        depth: int,
    ) -> None:
        nonlocal node_count, max_depth

        operator = node.get("Node Type")
        if not operator:
            raise ValueError("Plan node has no Node Type")

        operator = str(operator)
        relation = node.get("Relation Name")

        node_count += 1
        max_depth = max(max_depth, depth)

        tokens.add(f"plan:op={operator}")

        if parent_operator is None:
            tokens.add(f"plan:root={operator}")
        else:
            tokens.add(
                f"plan:edge={parent_operator}>{operator}"
            )

        if relation:
            tokens.add(f"plan:relation={relation}")
            tokens.add(
                f"plan:scan={operator}@{relation}"
            )

            if parent_operator is not None:
                tokens.add(
                    "plan:scan_edge="
                    f"{parent_operator}>{operator}@{relation}"
                )

        join_type = node.get("Join Type")
        if join_type:
            tokens.add(
                f"plan:join={operator}:{join_type}"
            )

        for field in CONDITION_FIELDS:
            if field in node:
                tokens.add(f"plan:has={field}")

        for child in node.get("Plans", []):
            visit(child, operator, depth + 1)

    visit(plan, parent_operator=None, depth=1)

    for threshold in DEPTH_THRESHOLDS:
        if max_depth >= threshold:
            tokens.add(f"plan:depth>={threshold}")

    for threshold in NODE_COUNT_THRESHOLDS:
        if node_count >= threshold:
            tokens.add(f"plan:nodes>={threshold}")

    return frozenset(tokens)