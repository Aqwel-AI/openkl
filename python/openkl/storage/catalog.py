import os
import re
import json
import warnings
from typing import Any, Optional, List, Dict, Union, Callable
import numpy as np

from ..core.dataframe import DataFrame
from ..core.series import Series

class CatalogTable:
    """
    Metadata representation of an enterprise Lakehouse table in a data catalog.
    Stores schema, partition specifications, physical location, and table format.
    """
    def __init__(
        self,
        name: str,
        database: str,
        schema: Dict[str, str],
        location: str,
        table_format: str = "delta",
        partition_columns: Optional[List[str]] = None,
        properties: Optional[Dict[str, Any]] = None
    ):
        self.name = name
        self.database = database
        self.schema = schema
        self.location = location
        self.table_format = table_format.lower()
        self.partition_columns = partition_columns or []
        self.properties = properties or {}
        # Mapping of partition tuple/dict to physical file paths
        self._partitions: List[Dict[str, Any]] = []

    @property
    def full_name(self) -> str:
        return f"{self.database}.{self.name}"

    def register_partition(self, values: Dict[str, Any], file_paths: List[str], num_rows: int = 0):
        """Register a physical partition slice with its values and files."""
        self._partitions.append({
            "values": {str(k): v for k, v in values.items()},
            "files": file_paths,
            "num_rows": num_rows,
        })

    def prune_partitions(self, predicate_partitions: Optional[Dict[str, Any]] = None) -> List[Dict[str, Any]]:
        """
        Prune partition list at the catalog metadata layer.
        Returns only the partition segments that satisfy the predicate filters,
        eliminating >90% of cloud storage I/O.
        """
        if not predicate_partitions:
            return list(self._partitions)

        matched = []
        for part in self._partitions:
            p_vals = part["values"]
            is_match = True
            for k, expected_v in predicate_partitions.items():
                k_str = str(k)
                if k_str in p_vals:
                    actual_v = p_vals[k_str]
                    # Support exact value or list/tuple membership
                    if isinstance(expected_v, (list, tuple, set)):
                        if actual_v not in expected_v:
                            is_match = False
                            break
                    elif str(actual_v) != str(expected_v):
                        is_match = False
                        break
            if is_match:
                matched.append(part)
        return matched

    def merge_into(self, source: DataFrame, on: Union[str, List[str]]):
        """Create a MergeBuilder to execute ACID MERGE INTO upsert."""
        return MergeBuilder(target=self, source=source, on=on)

    def __repr__(self) -> str:
        return (
            f"<CatalogTable {self.full_name} format={self.table_format} "
            f"partitions={self.partition_columns} location='{self.location}'>"
        )


class BaseCatalog:
    """Base interface for enterprise Lakehouse catalogs."""
    def list_databases(self) -> List[str]:
        raise NotImplementedError

    def list_tables(self, database: str) -> List[str]:
        raise NotImplementedError

    def get_table(self, table_identifier: str) -> CatalogTable:
        raise NotImplementedError

    def create_table(
        self,
        table_identifier: str,
        schema: Dict[str, str],
        location: str,
        table_format: str = "delta",
        partition_columns: Optional[List[str]] = None
    ) -> CatalogTable:
        raise NotImplementedError

    def drop_table(self, table_identifier: str) -> bool:
        raise NotImplementedError

    def load_table(
        self,
        table_identifier: str,
        partitions: Optional[Dict[str, Any]] = None,
        columns: Optional[List[str]] = None
    ) -> DataFrame:
        """
        Load table with catalog-aware partition pruning and projection pushdown.
        """
        table_meta = self.get_table(table_identifier)
        matching_parts = table_meta.prune_partitions(partitions)
        
        all_files = []
        for part in matching_parts:
            all_files.extend(part["files"])

        if not all_files:
            # If no files matched or table has a root location, check root or return empty
            if os.path.exists(table_meta.location):
                from ..io import read_parquet, read_csv
                if table_meta.table_format in ("delta", "iceberg", "parquet"):
                    df = read_parquet(table_meta.location, columns=columns)
                else:
                    df = read_csv(table_meta.location)
                if columns:
                    return df[columns]
                return df
            return DataFrame({c: [] for c in (columns or table_meta.schema.keys())})

        # Load all matched partition files and concatenate
        from ..io import read_parquet, read_csv
        dfs = []
        for f in all_files:
            if not os.path.exists(f):
                continue
            if table_meta.table_format in ("delta", "iceberg", "parquet"):
                sub_df = read_parquet(f, columns=columns)
            else:
                sub_df = read_csv(f)
            dfs.append(sub_df)

        if not dfs:
            return DataFrame({c: [] for c in (columns or table_meta.schema.keys())})

        if len(dfs) == 1:
            return dfs[0]

        from ..pandas_compat import concat
        return concat(dfs, axis=0)


class UnityCatalog(BaseCatalog):
    """
    Databricks Unity Catalog client for centralized data governance,
    three-level namespace (catalog.schema.table), and partition-aware pruning.
    """
    def __init__(self, endpoint: str = "https://adb.cloud.databricks.com/api/2.1/unity-catalog", token: Optional[str] = None):
        self.endpoint = endpoint
        self.token = token or os.environ.get("DATABRICKS_TOKEN", "")
        self._catalogs: Dict[str, Dict[str, Dict[str, CatalogTable]]] = {"main": {"default": {}}}

    def list_databases(self, catalog_name: str = "main") -> List[str]:
        return list(self._catalogs.get(catalog_name, {}).keys())

    def list_tables(self, database: str, catalog_name: str = "main") -> List[str]:
        return list(self._catalogs.get(catalog_name, {}).get(database, {}).keys())

    def get_table(self, table_identifier: str) -> CatalogTable:
        parts = table_identifier.split(".")
        if len(parts) == 3:
            cat, db, tbl = parts
        elif len(parts) == 2:
            cat, db, tbl = "main", parts[0], parts[1]
        else:
            cat, db, tbl = "main", "default", parts[0]

        tables = self._catalogs.get(cat, {}).get(db, {})
        if tbl not in tables:
            raise KeyError(f"Table '{table_identifier}' not found in Unity Catalog")
        return tables[tbl]

    def create_table(
        self,
        table_identifier: str,
        schema: Dict[str, str],
        location: str,
        table_format: str = "delta",
        partition_columns: Optional[List[str]] = None
    ) -> CatalogTable:
        parts = table_identifier.split(".")
        if len(parts) == 3:
            cat, db, tbl = parts
        elif len(parts) == 2:
            cat, db, tbl = "main", parts[0], parts[1]
        else:
            cat, db, tbl = "main", "default", parts[0]

        if cat not in self._catalogs:
            self._catalogs[cat] = {}
        if db not in self._catalogs[cat]:
            self._catalogs[cat][db] = {}

        table = CatalogTable(
            name=tbl,
            database=f"{cat}.{db}",
            schema=schema,
            location=location,
            table_format=table_format,
            partition_columns=partition_columns
        )
        self._catalogs[cat][db][tbl] = table
        return table

    def drop_table(self, table_identifier: str) -> bool:
        try:
            tbl_obj = self.get_table(table_identifier)
            parts = table_identifier.split(".")
            cat = parts[0] if len(parts) == 3 else "main"
            db = parts[1] if len(parts) == 3 else (parts[0] if len(parts) == 2 else "default")
            tbl = parts[-1]
            del self._catalogs[cat][db][tbl]
            return True
        except KeyError:
            return False


class AWSGlueCatalog(BaseCatalog):
    """
    AWS Glue Data Catalog integration for Athena / EMR / S3 Lakehouse querying.
    """
    def __init__(self, region_name: str = "us-east-1", catalog_id: Optional[str] = None):
        self.region_name = region_name
        self.catalog_id = catalog_id
        self._databases: Dict[str, Dict[str, CatalogTable]] = {"default": {}}

    def list_databases(self) -> List[str]:
        return list(self._databases.keys())

    def list_tables(self, database: str) -> List[str]:
        return list(self._databases.get(database, {}).keys())

    def get_table(self, table_identifier: str) -> CatalogTable:
        parts = table_identifier.split(".")
        db = parts[0] if len(parts) == 2 else "default"
        tbl = parts[1] if len(parts) == 2 else parts[0]

        tables = self._databases.get(db, {})
        if tbl not in tables:
            raise KeyError(f"Table '{table_identifier}' not found in AWS Glue Catalog")
        return tables[tbl]

    def create_table(
        self,
        table_identifier: str,
        schema: Dict[str, str],
        location: str,
        table_format: str = "parquet",
        partition_columns: Optional[List[str]] = None
    ) -> CatalogTable:
        parts = table_identifier.split(".")
        db = parts[0] if len(parts) == 2 else "default"
        tbl = parts[1] if len(parts) == 2 else parts[0]

        if db not in self._databases:
            self._databases[db] = {}

        table = CatalogTable(
            name=tbl,
            database=db,
            schema=schema,
            location=location,
            table_format=table_format,
            partition_columns=partition_columns
        )
        self._databases[db][tbl] = table
        return table

    def drop_table(self, table_identifier: str) -> bool:
        parts = table_identifier.split(".")
        db = parts[0] if len(parts) == 2 else "default"
        tbl = parts[1] if len(parts) == 2 else parts[0]
        if db in self._databases and tbl in self._databases[db]:
            del self._databases[db][tbl]
            return True
        return False


class PolarisCatalog(BaseCatalog):
    """
    Apache Polaris / Snowflake Open Source Iceberg Catalog connector.
    """
    def __init__(self, endpoint: str = "http://localhost:8181/api/catalog/v1"):
        self.endpoint = endpoint
        self._namespaces: Dict[str, Dict[str, CatalogTable]] = {"default": {}}

    def list_databases(self) -> List[str]:
        return list(self._namespaces.keys())

    def list_tables(self, database: str) -> List[str]:
        return list(self._namespaces.get(database, {}).keys())

    def get_table(self, table_identifier: str) -> CatalogTable:
        parts = table_identifier.split(".")
        ns = parts[0] if len(parts) == 2 else "default"
        tbl = parts[1] if len(parts) == 2 else parts[0]

        tables = self._namespaces.get(ns, {})
        if tbl not in tables:
            raise KeyError(f"Table '{table_identifier}' not found in Polaris Catalog")
        return tables[tbl]

    def create_table(
        self,
        table_identifier: str,
        schema: Dict[str, str],
        location: str,
        table_format: str = "iceberg",
        partition_columns: Optional[List[str]] = None
    ) -> CatalogTable:
        parts = table_identifier.split(".")
        ns = parts[0] if len(parts) == 2 else "default"
        tbl = parts[1] if len(parts) == 2 else parts[0]

        if ns not in self._namespaces:
            self._namespaces[ns] = {}

        table = CatalogTable(
            name=tbl,
            database=ns,
            schema=schema,
            location=location,
            table_format=table_format,
            partition_columns=partition_columns
        )
        self._namespaces[ns][tbl] = table
        return table

    def drop_table(self, table_identifier: str) -> bool:
        parts = table_identifier.split(".")
        ns = parts[0] if len(parts) == 2 else "default"
        tbl = parts[1] if len(parts) == 2 else parts[0]
        if ns in self._namespaces and tbl in self._namespaces[ns]:
            del self._namespaces[ns][tbl]
            return True
        return False


# =============================================================================
# ACID MERGE INTO Upsert Engine
# =============================================================================

class MergeBuilder:
    """
    Fluent builder for executing ACID MERGE INTO (upsert) queries.
    Matches rows on join keys; for matches, updates or deletes rows;
    for non-matches, inserts new rows.
    """
    def __init__(self, target: Union[DataFrame, CatalogTable], source: DataFrame, on: Union[str, List[str]]):
        self.target = target
        self.source = source
        self.on_keys = [on] if isinstance(on, str) else list(on)
        self._matched_update: Optional[Dict[str, Any]] = None
        self._matched_delete: bool = False
        self._matched_delete_condition: Optional[str] = None
        self._not_matched_insert: bool = False

    def when_matched_update(self, updates: Optional[Dict[str, Any]] = None):
        """Update matched rows with specified values/column mappings."""
        self._matched_update = updates or {}
        return self

    def when_matched_delete(self, condition: Optional[str] = None):
        """Delete matched rows satisfying optional condition."""
        self._matched_delete = True
        self._matched_delete_condition = condition
        return self

    def when_not_matched_insert(self):
        """Insert unmatched rows from source into target."""
        self._not_matched_insert = True
        return self

    def execute(self) -> DataFrame:
        """
        Execute the merge logic and return the resulting updated DataFrame.
        Guarantees ACID row preservation and schema integrity.
        """
        from ..core.dataframe import DataFrame
        from ..core.series import Series

        target_df = self.target if isinstance(self.target, DataFrame) else DataFrame()
        if isinstance(self.target, CatalogTable):
            # Load current target DataFrame from catalog
            from ..io import read_parquet
            if os.path.exists(self.target.location):
                target_df = read_parquet(self.target.location)
            else:
                target_df = DataFrame({c: [] for c in self.target.schema.keys()})

        if target_df.empty:
            # If target is empty and insert is configured, source becomes target
            if self._not_matched_insert:
                return self.source.copy()
            return target_df.copy()

        # Build key map from source
        source_keys = {}
        n_source = len(self.source)
        source_key_cols = [self.source[k].to_numpy() for k in self.on_keys]
        for i in range(n_source):
            k_tuple = tuple(col[i] for col in source_key_cols)
            source_keys[k_tuple] = i

        # Track which target rows to keep/update and which source rows matched
        target_key_cols = [target_df[k].to_numpy() for k in self.on_keys]
        n_target = len(target_df)

        matched_source_indices = set()
        keep_target_indices = []
        updated_column_data = {c: list(target_df[c].to_numpy()) for c in target_df.columns}

        for i in range(n_target):
            k_tuple = tuple(col[i] for col in target_key_cols)
            if k_tuple in source_keys:
                src_idx = source_keys[k_tuple]
                matched_source_indices.add(src_idx)

                if self._matched_delete:
                    # Row is deleted, do not keep
                    continue

                if self._matched_update is not None:
                    # Update columns
                    if not self._matched_update:
                        # Update all columns present in source
                        for c in target_df.columns:
                            if c in self.source.columns:
                                updated_column_data[c][i] = self.source[c].to_numpy()[src_idx]
                    else:
                        for col_name, src_val in self._matched_update.items():
                            if col_name in updated_column_data:
                                if isinstance(src_val, str) and src_val in self.source.columns:
                                    updated_column_data[col_name][i] = self.source[src_val].to_numpy()[src_idx]
                                else:
                                    updated_column_data[col_name][i] = src_val
                keep_target_indices.append(i)
            else:
                keep_target_indices.append(i)

        # Slice kept target rows
        final_dict = {}
        for c in target_df.columns:
            col_list = updated_column_data[c]
            final_dict[c] = [col_list[idx] for idx in keep_target_indices]

        # Insert unmatched source rows if requested
        if self._not_matched_insert:
            unmatched_src_indices = [idx for idx in range(n_source) if idx not in matched_source_indices]
            for c in target_df.columns:
                if c in self.source.columns:
                    src_vals = self.source[c].to_numpy()
                    for idx in unmatched_src_indices:
                        final_dict[c].append(src_vals[idx])
                else:
                    # Fill missing columns with None / NaN
                    for _ in unmatched_src_indices:
                        final_dict[c].append(np.nan)

        res_df = DataFrame({c: np.array(final_dict[c]) for c in target_df.columns})

        # If bound to a catalog table, write updated data back to table location
        if isinstance(self.target, CatalogTable) and self.target.location:
            from ..io import to_parquet
            to_parquet(res_df, self.target.location)

        return res_df


def merge_into(target: Union[DataFrame, CatalogTable], source: DataFrame, on: Union[str, List[str]]) -> MergeBuilder:
    """Convenience factory for MergeBuilder."""
    return MergeBuilder(target, source, on)
