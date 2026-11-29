"""Auditable entity matching, range joins, and relationships across tables."""

from bisect import bisect_right
from collections import Counter, defaultdict
from collections.abc import Mapping
from difflib import SequenceMatcher
from html import escape
from itertools import combinations

import numpy as np

from ._utils import check_frame, columns, gather, key_rows, numeric, positive_int, real, require_scalar, scalar_values
from .governance import _keys
from .historical import _times
from .matching import _match_input, _normalize, _one_word
from .reports import WorkflowReport


def _attach_matches(left, right, positions, right_columns, prefix):
    from ... import _openkl
    from ...core.dataframe import DataFrame
    from ...core.series import Series

    if not isinstance(prefix, str):
        raise TypeError("prefix must be a string")
    names = columns(right, right_columns)
    if any(prefix + name in left.columns for name in names):
        raise ValueError("Joined output names collide with left columns")
    if not getattr(_openkl, "_gather_preserves_nulls", False):
        raise RuntimeError("Joins require a null-preserving native build")
    indices = np.asarray(positions, dtype=np.int64).astype(np.uint64)
    data = {name: left[name] for name in left.columns}
    for name in names:
        require_scalar(right, name)
        output = prefix + name
        data[output] = Series(_openkl.take(right[name]._col, indices), name=output)
    return DataFrame(data)


class LinkageFunctions:
    def range_join(self, right, *, on, lower, upper, by=None, right_by=None,
                   right_columns=None, prefix="range_"):
        """Match each finite point to a non-overlapping [lower, upper) interval.

        Unmatched points retain null payloads. Intervals must have positive
        width and cannot overlap within a group. Touching boundaries are valid.
        """
        left, right = self._frame, check_frame(right)
        if by is None and right_by is not None:
            raise ValueError("Set both left and right group columns")
        groups = None if by is None else _keys(left, right, by, right_by)
        left_keys = key_rows(left, groups[0], allow_null=False, precise_time=True) if groups else [()] * len(left)
        right_keys = key_rows(right, groups[1], allow_null=False, precise_time=True) if groups else [()] * len(right)
        starts, _ = numeric(right, lower, finite=True)
        ends, _ = numeric(right, upper, finite=True)
        intervals = defaultdict(list)
        for row, (key, start, end) in enumerate(zip(right_keys, starts.tolist(), ends.tolist())):
            if start >= end:
                raise ValueError(f"Invalid range at right row {row}: expected lower < upper")
            intervals[key].append((start, end, row))
        lookup = {}
        for key, entries in intervals.items():
            entries.sort()
            if any(current[0] < previous[1] for previous, current in zip(entries, entries[1:])):
                raise ValueError(f"Overlapping ranges in group {key!r}")
            lookup[key] = [entry[0] for entry in entries]
        values, valid = numeric(left, on)
        positions = np.full(len(left), -1, dtype=np.int64)
        for row, (point, key, usable) in enumerate(zip(values.tolist(), left_keys, valid)):
            if not usable or key not in lookup:
                continue
            i = bisect_right(lookup[key], point) - 1
            if i >= 0 and point < intervals[key][i][1]:
                positions[row] = intervals[key][i][2]
        return WorkflowReport({"data": _attach_matches(left, right, positions, right_columns, prefix),
                               "right_positions": positions,
                               "unmatched_rows": np.flatnonzero(positions < 0)}, name="range_join")

    def nearest_geo_join(self, right, *, lat="lat", lon="lon", right_lat=None, right_lon=None,
                         max_distance_km=None, right_columns=None, prefix="nearest_", max_pairs=1_000_000):
        """Left join to the nearest right coordinate by great-circle distance.

        Coordinates are decimal degrees. Invalid coordinates are reported,
        missing coordinates never match, and the first right row wins ties.
        This exact search rejects jobs above max_pairs before comparing.
        """
        from ...extensions.geo import haversine_np

        left, right = self._frame, check_frame(right)
        max_pairs = positive_int(max_pairs, "max_pairs", zero=True)
        if max_distance_km is not None:
            max_distance_km = real(max_distance_km, "max_distance_km", low=0)

        def coordinates(frame, y, x):
            ys, vy = numeric(frame, y)
            xs, vx = numeric(frame, x)
            valid = vy & vx & (np.abs(ys.astype(float)) <= 90) & (np.abs(xs.astype(float)) <= 180)
            return ys, xs, valid

        ly, lx, lvalid = coordinates(left, lat, lon)
        ry, rx, rvalid = coordinates(right, lat if right_lat is None else right_lat,
                                     lon if right_lon is None else right_lon)
        left_rows, right_rows = np.flatnonzero(lvalid), np.flatnonzero(rvalid)
        if len(left_rows) * len(right_rows) > max_pairs:
            raise ValueError("Nearest coordinate comparisons exceed max_pairs")
        target_lat, target_lon = ry[right_rows].astype(float), rx[right_rows].astype(float)
        indices = np.full(len(left), -1, dtype=np.int64)
        distances = [None] * len(left)
        if len(right_rows):
            for row in left_rows:
                vector = haversine_np(float(ly[row]), float(lx[row]), target_lat, target_lon)
                match = int(np.argmin(vector))
                distance = float(vector[match])
                if max_distance_km is None or distance <= max_distance_km:
                    indices[row] = right_rows[match]
                    distances[row] = distance
        return WorkflowReport({"data": _attach_matches(left, right, indices, right_columns, prefix),
                               "right_positions": indices, "distance_km": distances,
                               "invalid_left_rows": np.flatnonzero(~lvalid),
                               "invalid_right_rows": np.flatnonzero(~rvalid)}, name="nearest_geo_join")

    def cluster_duplicate_entities(self, *, row_key, name, block_by=None, aliases=None,
                                   min_score=0.9, max_pairs=100_000, max_name_length=512):
        """Suggest duplicate clusters with stable row keys and scored link evidence.

        Clusters use transitive connectivity within exact blocks. They are
        suggestions for review. Null names or block keys are excluded.
        """
        frame = self._frame
        threshold = real(min_score, "min_score", low=0, high=1)
        max_pairs = positive_int(max_pairs, "max_pairs", zero=True)
        max_name_length = positive_int(max_name_length, "max_name_length")
        aliases = {} if aliases is None else dict(aliases)
        if any(not _one_word(key) or not _one_word(value) for key, value in aliases.items()):
            raise ValueError("Aliases must map normalized words to normalized words")
        keys = columns(frame, row_key)
        blocks = [] if block_by is None else columns(frame, block_by)
        records = _match_input(frame, keys, name, blocks)
        buckets = defaultdict(list)
        for i, (text, block) in enumerate(records.values()):
            if text is None or any(value is None for value in block):
                continue
            if len(text) > max_name_length:
                raise ValueError("Entity name exceeds max_name_length")
            normalized = _normalize(text, aliases)
            if len(normalized) > max_name_length:
                raise ValueError("Normalized entity name exceeds max_name_length")
            if normalized:
                buckets[block].append((i, normalized))
        comparisons = sum(len(rows) * (len(rows) - 1) // 2 for rows in buckets.values())
        if comparisons > max_pairs:
            raise ValueError("Entity comparisons exceed max_pairs; choose narrower blocks")

        roots = list(range(len(records)))
        record_keys = list(records)
        evidence = []

        def root(i):
            while i != roots[i]:
                roots[i] = roots[roots[i]]
                i = roots[i]
            return i

        for rows in buckets.values():
            for (a, text_a), (b, text_b) in combinations(rows, 2):
                if root(a) == root(b):
                    continue
                score = SequenceMatcher(None, text_a, text_b, autojunk=False).ratio()
                if score >= threshold:
                    roots[root(b)] = root(a)
                    evidence.append({"left_key": record_keys[a], "right_key": record_keys[b], "score": score})
        members = defaultdict(list)
        for i, key in enumerate(record_keys):
            members[root(i)].append(key)
        return WorkflowReport({"clusters": [ids for ids in members.values() if len(ids) > 1],
                               "evidence": evidence, "candidate_pairs": comparisons}, name="entity_clusters")

    def canonical_entities(self, *, by, source, preferences, updated_at=None):
        """Choose each field independently from a trusted source, then the newest row.

        preferences maps each output field to an ordered list of source values.
        Sources outside that list rank last. Null values are skipped.
        """
        from ... import _openkl
        from ...core.series import Series

        frame = self._frame
        by = columns(frame, by)
        if not isinstance(preferences, Mapping) or not preferences:
            raise ValueError("preferences must map fields to ordered source lists")
        names = columns(frame, list(preferences))
        if set(by) & set(names):
            raise ValueError("Entity keys cannot be replaced")
        sources = scalar_values(frame, source)
        timestamps = [0] * len(frame)
        if updated_at is not None:
            timestamps, dates = _times(frame, updated_at)
            if dates:
                timestamps = timestamps.astype("datetime64[ns]").astype(np.int64).tolist()
        grouped = defaultdict(list)
        for row, key in enumerate(key_rows(frame, by, allow_null=False, precise_time=True)):
            grouped[key].append(row)
        values_by_name = {name: scalar_values(frame, name) for name in names}
        data = gather(frame[by], [rows[0] for rows in grouped.values()])
        origins = {}
        for name in names:
            preferred = preferences[name]
            if not isinstance(preferred, (list, tuple)) or len(set(preferred)) != len(preferred):
                raise ValueError(f"{name!r} requires an ordered list of distinct sources")
            ranks = {label: i for i, label in enumerate(preferred)}
            positions, evidence = [], []
            for rows in grouped.values():
                candidates = [row for row in rows if values_by_name[name][row] is not None]
                chosen = min(candidates, key=lambda i: (ranks.get(sources[i], len(ranks)), -timestamps[i], i),
                             default=None)
                evidence.append(chosen)
                positions.append(rows[0] if chosen is None else chosen)
            indices = np.asarray(positions, dtype=np.uint64)
            if not getattr(_openkl, "_gather_preserves_nulls", False):
                raise RuntimeError("Canonical entities require a null-preserving native build")
            data[name] = Series(_openkl.take(frame[name]._col, indices), name=name)
            origins[name] = evidence
        return WorkflowReport({"data": data, "source_positions": origins}, name="canonical_entities")


def relationship_graph(tables, relationships):
    """Describe declared table links with observed cardinality and a Mermaid diagram."""
    if not isinstance(tables, Mapping) or any(not isinstance(name, str) for name in tables):
        raise TypeError("tables must map names to OpenKL DataFrames")
    nodes = [{"name": name, "rows": len(check_frame(frame))} for name, frame in tables.items()]
    identifiers = {node["name"]: f"T{i}" for i, node in enumerate(nodes)}

    def label(value):
        # Strip line breaks and escape diagram syntax inside quoted labels.
        return escape(value.replace("\n", " ").replace("\r", " "), quote=True).replace("|", "&#124;")

    chart = ["flowchart LR", *(f'    {identifiers[n["name"]]}["{label(n["name"])}"]' for n in nodes)]
    edges = []
    for relationship in relationships:
        spec = dict(relationship)
        left, right = spec.pop("left"), spec.pop("right")
        lhs, rhs = tables[left], tables[right]
        by, right_by = _keys(lhs, rhs, spec.pop("by"), spec.pop("right_by", None))
        if spec:
            raise ValueError(f"Unknown relationship options: {sorted(spec)}")
        a = Counter(key_rows(lhs, by, allow_null=False, precise_time=True))
        b = Counter(key_rows(rhs, right_by, allow_null=False, precise_time=True))
        left_card = "one" if max(a.values(), default=0) <= 1 else "many"
        right_card = "one" if max(b.values(), default=0) <= 1 else "many"
        cardinality = f"{left_card}_to_{right_card}"
        edges.append({"left": left, "right": right, "by": by, "right_by": right_by,
                      "cardinality": cardinality, "matched_keys": len(a.keys() & b.keys()),
                      "unmatched_left_rows": sum(a[key] for key in a.keys() - b.keys()),
                      "unmatched_right_rows": sum(b[key] for key in b.keys() - a.keys())})
        chart.append(f'    {identifiers[left]} -->|"{label(", ".join(by))} ({cardinality})"| {identifiers[right]}')
    return WorkflowReport({"nodes": nodes, "edges": edges, "mermaid": "\n".join(chart)}, name="relationship_graph")
