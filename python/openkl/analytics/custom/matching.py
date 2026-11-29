"""Reviewable text matches and reusable, explicitly approved join mappings."""

from collections import defaultdict
from difflib import SequenceMatcher
from heapq import nsmallest
from pathlib import Path
import unicodedata

import numpy as np

from ._utils import check_frame, columns, key_rows, positive_int, real, scalar_values
from .reports import WorkflowReport, dumps, loads


def _normalize(value, aliases):
    text = unicodedata.normalize("NFKC", value).casefold()
    words = "".join(char if char.isalnum() else " " for char in text).split()
    return " ".join(aliases.get(word, word) for word in words)


def _match_input(frame, key_names, name, blocks):
    keys = key_rows(frame, key_names, allow_null=False, precise_time=True)
    if len(set(keys)) != len(keys):
        raise ValueError("Match IDs must be unique")
    names = scalar_values(frame, name)
    if any(value is not None and not isinstance(value, str) for value in names):
        raise TypeError("Match names must be strings")
    groups = key_rows(frame, blocks, precise_time=True) if blocks else [()] * len(keys)
    return dict(zip(keys, zip(names, groups)))


def _one_word(value):
    return isinstance(value, str) and value.isalnum() and value == _normalize(value, {})


def _maximum_weight_assignment(weights):
    """Rectangular Hungarian assignment with at least one column per row."""
    n, m = weights.shape
    costs = (-weights).tolist()
    left_potential, right_potential = [0.0] * (n + 1), [0.0] * (m + 1)
    owner, previous = [0] * (m + 1), [0] * (m + 1)
    for row in range(1, n + 1):
        owner[0] = row
        column = 0
        slack, used = [float("inf")] * (m + 1), [False] * (m + 1)
        while True:
            used[column] = True
            i = owner[column]
            delta, next_column = float("inf"), 0
            for j in range(1, m + 1):
                if used[j]:
                    continue
                reduced = costs[i - 1][j - 1] - left_potential[i] - right_potential[j]
                if reduced < slack[j]:
                    slack[j], previous[j] = reduced, column
                if slack[j] < delta:
                    delta, next_column = slack[j], j
            for j in range(m + 1):
                if used[j]:
                    left_potential[owner[j]] += delta
                    right_potential[j] -= delta
                else:
                    slack[j] -= delta
            column = next_column
            if owner[column] == 0:
                break
        while column:
            parent = previous[column]
            owner[column] = owner[parent]
            column = parent
    return sorted((i - 1, j - 1) for j, i in enumerate(owner[1:], start=1) if i)


class MatchReview(WorkflowReport):
    """Suggestions from a fuzzy review, with an explicit approval operation."""

    def __init__(self, rows, specification, left, right, comparisons):
        super().__init__({"rows": rows, "comparisons": comparisons}, name="fuzzy_join_review")
        self._specification = specification
        self._evidence = {
            (row["left_key"], candidate["right_key"]):
            (left[row["left_key"]], right[candidate["right_key"]])
            for row in rows for candidate in row["candidates"]
        }

    def assign_one_to_one(self, *, max_matrix_cells=1_000_000, max_block_rows=256):
        """Find the maximum total similarity among the candidates shown in the review.

        Left and right keys may each be used once. Unmatched rows are allowed.
        This produces proposals only. Pass the returned pairs to approve()
        after inspection. Increase review top_k to consider more candidates.
        """
        budget = positive_int(max_matrix_cells, "max_matrix_cells")
        max_block_rows = positive_int(max_block_rows, "max_block_rows")
        blocks = defaultdict(list)
        all_left = [row["left_key"] for row in self["rows"]]
        for row in self["rows"]:
            if row["candidates"]:
                blocks[row["block"]].append(row)
        matched, unmatched = [], set(all_left)
        for entries in blocks.values():
            rights = list(dict.fromkeys(candidate["right_key"] for entry in entries
                                        for candidate in entry["candidates"]))
            rows, cols = len(entries), len(rights)
            if rows > max_block_rows:
                raise ValueError("Match assignment exceeds max_block_rows; narrow the match blocks")
            if rows * (cols + rows) > budget:
                raise ValueError("Match assignment exceeds max_matrix_cells; narrow the match blocks")
            index = {key: j for j, key in enumerate(rights)}
            weights = np.full((rows, cols + rows), -1.0)
            weights[:, cols:] = 0
            for i, entry in enumerate(entries):
                for candidate in entry["candidates"]:
                    score = candidate["score"]
                    if score > 0:
                        weights[i, index[candidate["right_key"]]] = score
            for i, j in _maximum_weight_assignment(weights):
                if j < cols:
                    left_key, right_key = entries[i]["left_key"], rights[j]
                    matched.append({"left_key": left_key, "right_key": right_key, "score": float(weights[i, j])})
                    unmatched.remove(left_key)
        return WorkflowReport({"matches": matched, "pairs": [(row["left_key"], row["right_key"]) for row in matched],
                               "unmatched_left_keys": [key for key in all_left if key in unmatched]},
                              name="one_to_one_assignment")

    def approve(self, pairs):
        """Return a mapping for explicitly approved (left key tuple, right key tuple) pairs."""
        records = {}
        for left_key, right_key in pairs:
            pair = tuple(left_key), tuple(right_key)
            if pair not in self._evidence:
                raise ValueError(f"Pair was not offered for review: {pair}")
            if pair[0] in records:
                raise ValueError(f"Multiple approvals for left key {pair[0]}")
            records[pair[0]] = (pair[1], *self._evidence[pair])
        return ApprovedMatches(self._specification, records)


class ApprovedMatches:
    """Reusable match approvals. Reapplication checks the originally reviewed text and block."""

    def __init__(self, specification, records):
        self._specification = specification
        self._records = records

    def save(self, path):
        """Save approved IDs and evidence as a versioned JSON file."""
        Path(path).write_text(dumps({"version": 1, "specification": self._specification,
                                     "records": self._records}) + "\n", encoding="utf-8")

    @classmethod
    def load(cls, path):
        """Load a mapping previously saved by OpenKL."""
        parsed = loads(Path(path).read_text(encoding="utf-8"))
        if (not isinstance(parsed, dict) or set(parsed) != {"version", "specification", "records"}
                or parsed["version"] != 1 or not isinstance(parsed["records"], dict)
                or not isinstance(parsed["specification"], tuple) or len(parsed["specification"]) != 6):
            raise ValueError("Invalid approved match mapping")
        return cls(parsed["specification"], parsed["records"])

    def apply(self, left, right, *, right_columns=None, prefix="matched_"):
        """Left join using current, explicitly approved matches. Report stale approvals."""
        from ... import _openkl
        from ...core.dataframe import DataFrame
        from ...core.series import Series
        from ._utils import require_scalar

        left, right = check_frame(left), check_frame(right)
        left_ids, right_ids, left_name, right_name, left_by, right_by = self._specification
        lhs = _match_input(left, left_ids, left_name, left_by)
        rhs = _match_input(right, right_ids, right_name, right_by)
        right_positions = {key: row for row, key in enumerate(rhs)}
        names = columns(right, right_columns)
        if not isinstance(prefix, str):
            raise TypeError("Prefix must be a string")
        if any(prefix + name in left.columns for name in names):
            raise ValueError("Matched output names collide with left columns")
        for name in names:
            require_scalar(right, name)
        if not getattr(_openkl, "_gather_preserves_nulls", False):
            raise RuntimeError("Approved matches require a null-preserving native build")

        positions = np.full(len(left), -1, dtype=np.int64)
        stale = []
        for row, (key, evidence) in enumerate(lhs.items()):
            if key not in self._records:
                continue
            match, old_left, old_right = self._records[key]
            if evidence != old_left or rhs.get(match) != old_right:
                stale.append({"left_key": key, "right_key": match,
                              "reason": "reviewed name or block changed, or right ID is missing"})
            else:
                positions[row] = right_positions[match]
        index = positions.astype(np.uint64)
        data = {name: left[name] for name in left.columns}
        for name in names:
            output = prefix + name
            data[output] = Series(_openkl.take(right[name]._col, index), name=output)
        return WorkflowReport({"data": DataFrame(data), "right_positions": positions,
                               "stale": stale, "matched_rows": int(np.count_nonzero(positions >= 0)),
                               "unmatched_positions": np.flatnonzero(positions < 0)},
                              name="approved_matches")


class MatchingFunctions:
    def fuzzy_join_review(self, right, *, left_id, right_id, left_on, right_on=None,
                          block_by=None, right_block_by=None, aliases=None,
                          min_score=0.7, ambiguity_margin=0.05, top_k=3,
                          max_comparisons=100_000, max_name_length=512):
        """Rank name matches within exact blocks. Every suggestion requires approval.

        Scores use normalized text and character sequence similarity. Null or
        empty text and null block keys are never candidates. IDs are returned
        as tuples, including when a dataset has a single key column.
        """
        left, right = self._frame, check_frame(right)
        left_ids, right_ids = columns(left, left_id), columns(right, right_id)
        right_on = left_on if right_on is None else right_on
        left_by = columns(left, block_by) if block_by is not None else []
        right_by = columns(right, right_block_by) if right_block_by is not None else columns(right, left_by, nonempty=False)
        if len(left_by) != len(right_by):
            raise ValueError("Left and right block keys must have the same arity")
        if any(str(left[a].dtype) != str(right[b].dtype) for a, b in zip(left_by, right_by)):
            raise TypeError("Block key dtypes must match")
        real(min_score, "min_score", low=0, high=1)
        real(ambiguity_margin, "ambiguity_margin", low=0, high=1)
        positive_int(top_k, "top_k")
        positive_int(max_comparisons, "max_comparisons", zero=True)
        positive_int(max_name_length, "max_name_length")
        aliases = {} if aliases is None else dict(aliases)
        if any(not _one_word(src) or not _one_word(dst) for src, dst in aliases.items()):
            raise ValueError("Aliases must map normalized words to normalized words")

        lhs = _match_input(left, left_ids, left_on, left_by)
        rhs = _match_input(right, right_ids, right_on, right_by)

        def normalized_name(name):
            if name is not None and len(name) > max_name_length:
                raise ValueError("Match name exceeds max_name_length")
            result = _normalize(name, aliases) if name else ""
            if len(result) > max_name_length:
                raise ValueError("Normalized match name exceeds max_name_length")
            return result

        buckets = defaultdict(list)
        for key, (name, block) in rhs.items():
            normalized = normalized_name(name)
            if normalized and not any(value is None for value in block):
                buckets[block].append((key, name, normalized))

        rows, comparisons = [], 0
        for key, (name, block) in lhs.items():
            normalized = normalized_name(name)
            candidates = buckets.get(block, ()) if normalized else ()
            comparisons += len(candidates)
            if comparisons > max_comparisons:
                raise ValueError("Fuzzy join comparison limit exceeded. Use more selective block keys.")

            def scores():
                for right_key, right_name, target in candidates:
                    if normalized == target:
                        score, method = 1.0, "normalized_exact"
                    else:
                        score = SequenceMatcher(None, normalized, target, autojunk=False).ratio()
                        method = "character_similarity"
                    if score >= min_score:
                        yield {"right_key": right_key, "right_value": right_name,
                               "right_normalized": target, "score": score, "method": method}

            ranked = nsmallest(max(2, top_k), scores(), key=lambda item: -item["score"])
            ambiguous = len(ranked) >= 2 and ranked[0]["score"] - ranked[1]["score"] <= ambiguity_margin
            status = "ambiguous" if ambiguous else "suggested" if ranked else "unmatched"
            rows.append({"left_key": key, "left_value": name, "left_normalized": normalized, "block": block,
                         "status": status, "candidates": ranked[:top_k]})
        return MatchReview(rows, (left_ids, right_ids, left_on, right_on, left_by, right_by),
                           lhs, rhs, comparisons)
