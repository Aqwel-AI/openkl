"""Load selected sheets and cell ranges from an XLSX workbook."""

from collections.abc import Mapping
from pathlib import Path

from ..analytics.custom._utils import positive_int
from ..analytics.custom.reports import WorkflowReport
from ._arrow_scalar import declared_array, frame_from_scalar_table


def read_excel_sheets(path, *, sheets=None, ranges=None, header_rows=None, schemas=None,
                      source_column="source_sheet"):
    """Return a typed DataFrame for each selected sheet.

    ranges maps sheet names to closed Excel ranges such as A3:D100.
    header_rows gives absolute one-based worksheet row numbers. By default
    the header is the first row in the range or worksheet. schemas optionally
    maps sheets to column/Arrow-type mappings. Formulas use cached values.
    """
    import pyarrow as pa
    from openpyxl import load_workbook
    from openpyxl.utils.cell import range_boundaries

    options = {}
    for name, value in (("ranges", ranges), ("header_rows", header_rows), ("schemas", schemas)):
        if value is not None and not isinstance(value, Mapping):
            raise TypeError(f"{name} must map sheet names to settings")
        options[name] = value or {}
    if source_column is not None and (not isinstance(source_column, str) or not source_column):
        raise ValueError("source_column must be a nonempty string or None")

    book = load_workbook(Path(path), read_only=True, data_only=True)
    frames, summary = {}, []
    try:
        selected = book.sheetnames if sheets is None else [sheets] if isinstance(sheets, str) else list(sheets)
        if not selected or len(set(selected)) != len(selected) or set(selected) - set(book.sheetnames):
            raise ValueError("Select distinct, existing worksheet names")
        for name, settings in options.items():
            if settings.keys() - set(selected):
                raise ValueError(f"{name} refers to unselected sheets")
        for title in selected:
            sheet = book[title]
            area = options["ranges"].get(title)
            if area is None:
                first_col, first_row, last_col, last_row = 1, 1, sheet.max_column, sheet.max_row
            else:
                first_col, first_row, last_col, last_row = range_boundaries(area)
                if None in (first_col, first_row, last_col, last_row):
                    raise ValueError("Use a closed cell range such as A3:D100")
            header = positive_int(options["header_rows"].get(title, first_row), "header row")
            if header < first_row or last_row is not None and header > last_row:
                raise ValueError(f"{title}: header row is outside the selected range")
            records = sheet.iter_rows(min_row=header, max_row=last_row, min_col=first_col,
                                      max_col=last_col, values_only=True)
            names = list(next(records, ()))
            # Workbook dimensions can include formatted cells beyond the used range.
            if area is None:
                while names and names[-1] is None:
                    names.pop()
            if not names or any(not isinstance(name, str) or not name.strip() for name in names):
                raise ValueError(f"{title}: every selected column needs a text header")
            if len(set(names)) != len(names) or source_column in names:
                raise ValueError(f"{title}: duplicate header or reserved source column")
            schema = options["schemas"].get(title, {})
            if not isinstance(schema, Mapping) or schema.keys() - set(names):
                raise ValueError(f"{title}: schema must use selected column names")
            values = {name: [] for name in names}
            for row in records:
                cells = row[:len(names)]
                if any(value is not None for value in cells):
                    for name, value in zip(names, cells):
                        values[name].append(value)
            arrays = []
            for name in names:
                dtype = schema.get(name)
                if isinstance(dtype, str):
                    dtype = pa.type_for_alias(dtype)
                try:
                    array = pa.array(values[name]) if dtype is None else declared_array(values[name], dtype)
                except (TypeError, ValueError, OverflowError) as exc:
                    raise ValueError(f"{title}: invalid values in {name!r}: {exc}") from exc
                arrays.append(array)
            count = len(arrays[0])
            if source_column is not None:
                names.append(source_column)
                arrays.append(pa.array([title] * count, type=pa.string()))
            frames[title] = frame_from_scalar_table(pa.Table.from_arrays(arrays, names=names))
            summary.append({"sheet": title, "range": area, "header_row": header, "rows": count})
    finally:
        book.close()
    return WorkflowReport({"sheets": frames, "rows": sum(item["rows"] for item in summary),
                           "sources": summary}, name="excel_sheets")
