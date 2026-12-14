"""Developer-oriented local data file utilities backed by PyArrow.

CSV and Parquet are supported. Operations that return an Arrow table load their
result into memory; scan operations use Arrow batches where possible.
"""
from pathlib import Path
from . import _openkl as _native


def detect_format(path):
    """Detect Parquet by its magic bytes, or CSV from a recognized extension."""
    return _native._file_detect_format(path)


def _dataset(path):
    import pyarrow.dataset as ds
    return ds.dataset(str(path), format=detect_format(path))


def infer_schema(path):
    """Return the Arrow schema inferred from a CSV or stored in Parquet."""
    return _dataset(path).schema


def inspect(path):
    """Return file size, format, and schema; CSV schema inference reads a sample."""
    path = Path(path)
    return {'path': str(path), 'size_bytes': path.stat().st_size,
            'format': detect_format(path), 'schema': infer_schema(path)}


def list_files(folder, *, pattern='*', recursive=False):
    """Return matching regular files in deterministic order."""
    root = Path(folder)
    if not root.is_dir():
        raise NotADirectoryError(root)
    return sorted(p for p in (root.rglob(pattern) if recursive else root.glob(pattern)) if p.is_file())


def read(path, *, columns=None, filter=None):
    """Read a dataset into an Arrow table, optionally projecting and filtering."""
    return _dataset(path).to_table(columns=columns, filter=filter)


def read_batches(path, *, columns=None, filter=None, batch_size=65536):
    """Yield Arrow record batches without materializing the complete dataset."""
    if batch_size <= 0:
        raise ValueError('batch_size must be positive')
    yield from _dataset(path).scanner(columns=columns, filter=filter, batch_size=batch_size).to_batches()


def preview(path, *, rows=10):
    """Read up to rows rows from a file."""
    if rows < 0:
        raise ValueError('rows must be nonnegative')
    return _dataset(path).head(rows)


def search_rows(path, *, expression, columns=None, batch_size=65536):
    """Yield matching Arrow batches using a PyArrow dataset expression."""
    return read_batches(path, columns=columns, filter=expression, batch_size=batch_size)


def read_many(paths, *, columns=None, filter=None):
    """Read files with identical schemas into one Arrow table."""
    return _native._file_read_many(paths, columns, filter)


def convert(source, destination, *, batch_size=65536):
    """Stream CSV or Parquet to a new CSV or Parquet file.

    The destination must not exist; a temporary file is published after success.
    """
    return _native._file_convert(source, destination, batch_size, None)


def merge(paths, destination, *, batch_size=65536):
    """Stream files with identical schemas into a new CSV or Parquet file.

    Inputs are processed in order. The destination must not already exist.
    """
    return _native._file_merge(paths, destination, batch_size)


def filter_to_file(source, destination, *, filter, batch_size=65536):
    """Stream rows matching an Arrow dataset expression to a new file."""
    if filter is None:
        raise ValueError("filter must be a PyArrow dataset expression")
    return _native._file_convert(source, destination, batch_size, filter)


def validate(path, *, schema, batch_size=65536):
    """Compare Arrow schemas and fully scan matching files for read errors.

    Schema matching does not enforce nullability or other business rules.
    Corrupt or unreadable data raises an exception.
    """
    return _native._file_validate(path, schema, batch_size)


def compare_schema(paths):
    """Compare each schema with the first, including columns and type changes."""
    return _native._file_compare_schema(paths)


def check_compatibility(paths):
    """Check exact schema compatibility; no implicit type promotion is assumed."""
    results = compare_schema(paths)
    return {'compatible': bool(results) and all(r['matches_first'] for r in results), 'files': results}


def find_corrupt(paths):
    """Fully scan files and return errors for those that cannot be read."""
    errors = []
    for path in paths:
        try:
            for _ in read_batches(path):
                pass
        except (OSError, ValueError, ImportError) as exc:
            errors.append({'path': str(path), 'error': str(exc)})
        except Exception as exc:
            # Arrow uses its own exception classes for malformed data.
            import pyarrow as pa
            if not isinstance(exc, pa.ArrowException):
                raise
            errors.append({'path': str(path), 'error': str(exc)})
    return errors


def fingerprint(path, *, chunk_size=1024 * 1024):
    """Return a SHA-256 content fingerprint."""
    return _native._file_fingerprint(path, chunk_size)


def checkpoint(paths):
    """Record content fingerprints for a supplied set of local files."""
    return {str(Path(path)): fingerprint(path) for path in paths}


def changed_files(saved, paths=None):
    """Compare a checkpoint with paths; pass paths to detect newly added files."""
    paths = list(saved) if paths is None else [str(Path(p)) for p in paths]
    current = set(paths)
    previous = set(saved)
    removed = sorted(p for p in previous if p not in current or not Path(p).exists())
    added = sorted(p for p in current - previous if Path(p).exists())
    modified = sorted(p for p in previous & current if Path(p).exists() and fingerprint(p) != saved[p])
    return {'added': added, 'removed': removed, 'modified': modified}


def summarize_folder(folder, *, recursive=False):
    """Summarize file counts and bytes by extension."""
    groups = {}
    for path in list_files(folder, recursive=recursive):
        ext = path.suffix.lower() or '(none)'
        group = groups.setdefault(ext, {'count': 0, 'size_bytes': 0})
        group['count'] += 1
        group['size_bytes'] += path.stat().st_size
    return groups


def profile(path, **kwargs):
    """Use OpenKL's existing bounded-memory CSV/Parquet profiler."""
    from .storage.file_profile import profile_file
    return profile_file(path, **kwargs)


def find_duplicates(path, *, keys, return_rows=False):
    """Return duplicate key combinations and their row counts as an Arrow table.

    This operation keeps grouped keys in memory. Null keys are grouped together.
    If return_rows is True, load the full input and return every duplicate
    row in input order. Null and NaN keys are grouped together respectively.
    """
    if return_rows:
        return _native._file_duplicate_rows(path, keys)
    import pyarrow.compute as pc
    keys = [keys] if isinstance(keys, str) else list(keys)
    if not keys or len(keys) != len(set(keys)):
        raise ValueError('keys must contain distinct column names')
    table = read(path, columns=keys)
    # A constant column counts rows even when a key contains nulls.
    import pyarrow as pa
    marker = '__openkl_row_count__'
    while marker in keys:
        marker += '_'
    table = table.append_column(marker, pa.repeat(1, table.num_rows))
    groups = table.group_by(keys).aggregate([(marker, 'sum')])
    count = marker + '_sum'
    return groups.filter(pc.greater(groups[count], 1)).rename_columns(keys + ['count'])


def check_quality(path, *, keys=None, batch_size=65536):
    """Count rows and nulls exactly; optionally report duplicate key groups.

    Duplicate detection materializes the selected keys in memory.
    """
    rows = 0
    nulls = {name: 0 for name in infer_schema(path).names}
    for batch in read_batches(path, batch_size=batch_size):
        rows += batch.num_rows
        for i, name in enumerate(batch.schema.names):
            nulls[name] += batch.column(i).null_count
    result = {'rows': rows, 'null_counts': nulls}
    if keys is not None:
        result['duplicate_groups'] = find_duplicates(path, keys=keys)
    return result


def inspect_nulls(path, *, batch_size=65536):
    """Count nulls and report their fraction in each column, in batches."""
    return _native._file_inspect_nulls(path, batch_size)


def column_stats(path, *, columns=None):
    """Return min, max, mean and null count for numeric columns.

    The selected columns are materialized in memory.
    """
    return _native._file_column_stats(path, columns)


def check_integrity(path, *, batch_size=65536, verify_checksums=False):
    """Scan a file and report read errors; this does not validate business rules.

    For Parquet, verify_checksums asks Arrow to verify page checksums when
    present. A successful scan does not imply the file contains checksums.
    """
    return _native._file_check_integrity(path, batch_size, verify_checksums)


def create_manifest(paths):
    """Return paths, sizes, formats, Arrow schemas and SHA-256 fingerprints.

    Inputs must remain unchanged while their metadata and hashes are read.
    """
    return _native._file_create_manifest(paths)


def rename_columns(path, output, *, mapping, batch_size=65536):
    """Rename columns and write a new file; input is materialized in memory."""
    return _native._file_transform_columns(path, output, mapping, True, batch_size)


def cast_columns(path, output, *, types, batch_size=65536):
    """Safely cast columns to Arrow types and write a new file.

    The input is materialized in memory; unsafe conversions raise an error.
    """
    return _native._file_transform_columns(path, output, types, False, batch_size)


def sort_to_file(path, output, *, by, batch_size=65536):
    """Sort by a name or Arrow (column, order) pairs and write a new file.

    Sorting materializes the input in memory.
    """
    return _native._file_sort_to_file(path, output, by, batch_size)


def aggregate_to_file(path, output, *, by, metrics, batch_size=65536):
    """Aggregate using Arrow group-by keys and (column, function) pairs.

    The input is materialized in memory.
    """
    return _native._file_aggregate_to_file(path, output, by, metrics, batch_size)


def join_to_file(left, right, output, *, on, join_type='inner', batch_size=65536):
    """Join Arrow-compatible datasets on shared keys and write a new file.

    Inputs and output are materialized in memory; row order is not guaranteed.
    """
    return _native._file_join_to_file(left, right, output, on, join_type, batch_size)


def inspect_cardinality(path, *, columns=None):
    """Count distinct non-null values exactly; selected columns load into memory."""
    return _native._file_inspect_cardinality(path, columns)


def compress(path, output, *, codec='zstd', batch_size=65536):
    """Write a new Parquet file with the requested Arrow compression codec."""
    return _native._file_compress(path, output, codec, batch_size)


def sample(path, output, *, rows, seed=0, batch_size=65536):
    """Sample rows without replacement using a seed and write a new file.

    Returns at most the available row count. The input and row indices are
    materialized in memory; sample ordering can differ across platforms.
    """
    return _native._file_sample(path, output, rows, seed, batch_size)


def check_constraints(path, *, rules):
    """Check per-column not_null, unique, min, max and allowed-value rules. Nulls are ignored
    by unique, min, max and allowed; combine with not_null to reject missing values.
    NaN values do not fail range comparisons under Arrow semantics.

    Example: rules={"id": {"not_null": True, "unique": True}}. The selected
    columns are materialized in memory; unsupported rules raise an error.
    """
    return _native._file_check_constraints(path, rules)


def audit(path, *, rules=None, batch_size=65536):
    """Report integrity, schema, nulls, numeric statistics and supplied rules.

    Numeric statistics and constraint columns are materialized in memory.
    For unreadable input the result contains only the integrity report.
    """
    return _native._file_audit(path, {} if rules is None else rules, batch_size)


def compare_data(old, new, *, keys):
    """Compare rows by unique non-null keys, reporting added, removed and changed rows.

    Schemas must match exactly; keys must be hashable and floating keys finite.
    Both inputs and result records are materialized in memory.
    """
    return _native._file_compare_data(old, new, keys)


def deduplicate(path, output, *, keys, batch_size=65536):
    """Keep the first row for each non-null, hashable key; write a new file.

    Floating-point keys must be finite. The input is materialized in memory.
    """
    return _native._file_deduplicate(path, output, keys, batch_size)


def split(path, output_dir, *, rows, format="parquet", batch_size=65536):
    """Split CSV or Parquet into ordered files with at most ``rows`` rows.

    ``output_dir`` must not exist, and its parent must exist and support hard
    links. The output directory can be visible while files are being published.
    Empty inputs produce one empty file with the input schema.
    """
    return _native._file_split(path, output_dir, rows, format, batch_size)


def inspect_outliers(path, *, column, multiplier=1.5):
    """Return rows outside the IQR fences of one numeric column.

    Quartiles use Arrow's default linear interpolation. Null and non-finite
    values are excluded from both the quartiles and outlier rows. Quartiles and
    fences use floating-point values, which may lose precision for large
    integers. The input is loaded into memory; no corrections are made.
    """
    return _native._file_inspect_outliers(path, column, multiplier)


def explain_scan(path, *, filters=()):
    """Explain Parquet file and row-group pruning for supported filter tuples.

    Counts describe metadata candidates before row-level filtering.
    """
    from .analytics.scan import preview_parquet_pruning
    return preview_parquet_pruning(path, filters=filters)


def partition(path, output_dir, *, by, rows_per_file=250_000, batch_size=65536,
              compression='snappy'):
    """Write a Hive-partitioned Parquet dataset using the existing batch writer.

    The output is a uniquely named subdirectory under ``output_dir``. The
    ``by`` columns are stored in directory names; row order is not guaranteed.
    """
    if batch_size <= 0:
        raise ValueError('batch_size must be positive')
    from .storage.batches import write_partitioned_parquet
    reader = _dataset(path).scanner(batch_size=batch_size).to_reader()
    return write_partitioned_parquet(reader, output_dir, by=by,
                                     rows_per_file=rows_per_file, compression=compression)


def mask_columns(path, output, *, rules, batch_size=65536):
    """Replace entire columns using explicit null or constant rules.

    Example: rules={"email": {"mode": "null"}, "name": {"mode":
    "constant", "value": "redacted"}}. This loads the input into memory.
    Masking selected columns does not guarantee anonymity.
    """
    return _native._file_mask_columns(path, output, rules, batch_size)


def normalize(path, output, *, rules, batch_size=65536):
    """Apply explicit Unicode whitespace trimming and lowercasing to text columns.

    Example: rules={"name": {"trim": True, "lower": True}}. Nulls are
    preserved. The input is materialized in memory; output must not exist.
    """
    return _native._file_normalize(path, output, rules, batch_size)


def extract_errors(path, output_dir, *, rules, batch_size=65536):
    """Write accepted and rejected Parquet rows and return row-level reasons.

    Rules support per-column not_null, min, max and allowed, e.g.
    {"age": {"not_null": True, "min": 0}}. Nulls and NaN do not fail range
    comparisons; add not_null for nulls. The input and errors are materialized
    in memory. The new output directory may be visible during publication and
    its parent must support hard links.
    """
    return _native._file_extract_errors(path, output_dir, rules, batch_size)


def reconcile_schema(paths, output, *, columns_policy='union', type_policy='safe', batch_size=65536):
    """Combine files using explicit column and type reconciliation policies.

    ``columns_policy`` is union or exact; ``type_policy`` is safe or exact.
    Safe mode uses Arrow schema promotion and checked casts. Missing columns
    are null-filled in union mode. Inputs are materialized in memory.
    """
    return _native._file_reconcile_schema(paths, output, columns_policy, type_policy, batch_size)


def benchmark(path, *, batch_size=65536):
    """Measure one full Arrow scan and file-byte throughput.

    Peak process memory is a lifetime high-water mark, not memory allocated by
    this scan. Results depend on caching and are not a comparison to libraries.
    """
    return _native._file_benchmark(path, batch_size)


def estimate_output_size(path, *, format, sample_rows=10000):
    """Extrapolate CSV or Parquet output bytes from the first rows.

    Sampling may not represent the full dataset, and sample file overhead is
    included. Counting CSV rows can scan the entire input. No file is written.
    """
    return _native._file_estimate_output_size(path, format, sample_rows)


def check_encoding(path, *, max_errors=1000):
    """Validate UTF-8 bytes, report invalid offsets, and detect common BOMs.

    A BOM suggests an encoding but does not validate UTF-16/UTF-32. Files that
    are valid UTF-8 may also be binary; other encodings are not inferred.
    """
    return _native._file_check_encoding(path, max_errors)


def convert_encoding(path, output, *, source_encoding, target_encoding='utf-8', chunk_chars=65536):
    """Convert text between explicitly named encodings with strict error handling.

    Line endings are preserved. Output must not exist, and its directory must
    support hard links. A failed conversion removes its temporary file.
    """
    return _native._file_convert_encoding(path, output, source_encoding, target_encoding, chunk_chars)


def repair_csv(path, output, *, on_invalid):
    """Rewrite UTF-8 CSV while explicitly skipping rows with wrong field counts.

    Pass on_invalid='skip' to opt in. Returns skipped row text and field counts;
    text may contain sensitive data. Fields are treated as strings to preserve
    values such as leading zeros. Serialization and quoting can change. This
    does not repair arbitrary malformed quoting or recover invalid UTF-8.
    Output must not exist and its directory must support hard links.
    """
    return _native._file_repair_csv(path, output, on_invalid)


def detect_sensitive_columns(path, *, sample_rows=1000):
    """Suggest columns using name and sampled email-pattern heuristics.

    This is a review aid, not a privacy guarantee or exhaustive detection. It
    reads only the initial sample and does not return sampled values.
    """
    return _native._file_detect_sensitive_columns(path, sample_rows)
