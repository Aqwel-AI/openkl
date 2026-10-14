import re
import math
from typing import Dict, List, Optional, Any, Union
from ..core.dataframe import DataFrame


class ColumnSchema:
    def __init__(self, name: str, dtype: str, description: str = "", distinct_count: int = 0):
        self.name = name
        self.dtype = dtype
        self.description = description
        self.distinct_count = distinct_count


class TableSchema:
    def __init__(self, name: str, columns: List[ColumnSchema], row_count: int = 0):
        self.name = name
        self.columns = columns
        self.row_count = row_count

    def find_column(self, col_name: str) -> Optional[ColumnSchema]:
        target = col_name.lower()
        for col in self.columns:
            if col.name.lower() == target:
                return col
        for col in self.columns:
            c_low = col.name.lower()
            if c_low + "s" == target or target + "s" == c_low:
                return col
        return None

    def to_prompt_string(self) -> str:
        lines = [f"Table: {self.name} ({self.row_count} rows)", "Columns:"]
        for c in self.columns:
            desc = f": {c.description}" if c.description else ""
            dist = f" [approx {c.distinct_count} distinct]" if c.distinct_count > 0 else ""
            lines.append(f"  - {c.name} ({c.dtype}){desc}{dist}")
        return "\n".join(lines)


class SchemaContext:
    def __init__(self):
        self._tables: Dict[str, TableSchema] = {}

    def register_table(self, name: str, df: DataFrame, description: str = ""):
        cols = []
        for col_name in df.columns:
            dtype_str = str(df[col_name].dtype)
            cols.append(ColumnSchema(name=col_name, dtype=dtype_str, description=description))
        self._tables[name] = TableSchema(name=name, columns=cols, row_count=len(df))

    def get_table(self, name: str) -> Optional[TableSchema]:
        return self._tables.get(name)

    @property
    def table_names(self) -> List[str]:
        return list(self._tables.keys())

    def generate_grounded_prompt(self, query: str) -> str:
        out = ["-- OpenKL Grounded Text-to-SQL Schema Prompt --"]
        for t in self._tables.values():
            out.append(t.to_prompt_string())
        out.append(f"Question: {query}")
        out.append("Generate optimized OpenKL ANSI SQL:")
        return "\n".join(out)


class NLQResult:
    def __init__(self, raw_query: str, generated_sql: str, primary_table: str,
                 referenced_columns: List[str], plan_explanation: str,
                 estimated_cost_ms: float, confidence_score: float = 0.95,
                 is_valid: bool = True, error_message: str = ""):
        self.raw_query = raw_query
        self.generated_sql = generated_sql
        self.primary_table = primary_table
        self.referenced_columns = referenced_columns
        self.plan_explanation = plan_explanation
        self.estimated_cost_ms = estimated_cost_ms
        self.confidence_score = confidence_score
        self.is_valid = is_valid
        self.error_message = error_message

    def __repr__(self) -> str:
        return (f"<NLQResult sql='{self.generated_sql}' table='{self.primary_table}' "
                f"cost={self.estimated_cost_ms:.3f}ms conf={self.confidence_score:.2f}>")


class NLQTranslator:
    """Translates user natural language questions into grounded ANSI SQL for OpenKL."""

    def __init__(self):
        pass

    def estimate_plan_cost_ms(self, sql: str, row_count: int) -> float:
        rows = max(100.0, float(row_count))
        scan_cost = (rows * 32.0) / (5.0 * 1e6)
        filter_factor = 0.2 if "WHERE" in sql else 1.0
        agg_cost = (rows * filter_factor * 16.0) / (2.0 * 1e6) if "GROUP BY" in sql else 0.0
        sort_cost = (rows * filter_factor * math.log2(max(2.0, rows * filter_factor))) / 1e6 if "ORDER BY" in sql else 0.0
        return max(0.001, scan_cost + agg_cost + sort_cost)

    def translate(self, prompt: str, context: Optional[SchemaContext] = None, default_table: str = "df") -> NLQResult:
        table_name = default_table
        schema = None
        if context and context.table_names:
            matched_table = None
            for t in context.table_names:
                if t.lower() in prompt.lower():
                    matched_table = t
                    break
            if matched_table:
                table_name = matched_table
            elif default_table not in context.table_names:
                table_name = context.table_names[0]
            schema = context.get_table(table_name)
        elif context and default_table in context.table_names:
            schema = context.get_table(default_table)

        low = prompt.lower()
        referenced_cols = []

        # 1. Detect Limit / Top-K
        limit_val = 0
        limit_m = re.search(r"(?:top|first|limit|highest|bottom|lowest)\s+(\d+)", low)
        if limit_m:
            limit_val = int(limit_m.group(1))
        is_bottom = ("bottom" in low or "lowest" in low)

        # 2. Detect Group By
        groupby_col = ""
        gb_m = re.search(r"(?:by|per|for each|grouped by)\s+([a-zA-Z0-9_]+)", low)
        if gb_m:
            cand = gb_m.group(1)
            if schema:
                c = schema.find_column(cand)
                groupby_col = c.name if c else cand
            else:
                groupby_col = cand

        # 3. Detect Aggregations
        agg_func = ""
        agg_col = ""
        if any(w in low for w in ["average", "mean", "avg"]):
            agg_func = "AVG"
        elif any(w in low for w in ["sum", "total"]):
            agg_func = "SUM"
        elif "count" in low:
            agg_func = "COUNT"
        elif any(w in low for w in ["min", "minimum"]):
            agg_func = "MIN"
        elif any(w in low for w in ["max", "maximum"]):
            agg_func = "MAX"

        if agg_func and agg_func != "COUNT":
            if schema:
                for c in schema.columns:
                    if c.name.lower() in low and c.name != groupby_col:
                        agg_col = c.name
                        break
                if not agg_col and groupby_col:
                    for c in schema.columns:
                        if c.name != groupby_col and ("float" in c.dtype or "int" in c.dtype):
                            agg_col = c.name
                            break
            if not agg_col:
                # Find common words like salary, amount, revenue, sales, cost, price
                for metric in ["salary", "amount", "revenue", "sales", "cost", "price", "fare", "tip", "spend"]:
                    if metric in low and metric != groupby_col:
                        agg_col = metric
                        break

        # 4. Detect Filter / WHERE clause
        where_clause = ""
        f_m = re.search(r"(?:where|filter|with|having)\s+([a-zA-Z0-9_]+)\s*(>=|<=|>|<|==|=|!=)\s*([a-zA-Z0-9_.'\"]+)", low)
        if f_m:
            f_col = f_m.group(1)
            op = "=" if f_m.group(2) == "==" else f_m.group(2)
            val = f_m.group(3)
            if schema:
                c = schema.find_column(f_col)
                if c:
                    f_col = c.name
            where_clause = f"{f_col} {op} {val}"
            referenced_cols.append(f_col)

        # 5. Detect Order By
        order_col = ""
        order_dir = "ASC" if is_bottom else "DESC"
        o_m = re.search(r"(?:order by|sort by|by)\s+([a-zA-Z0-9_]+)(?:\s+(asc|desc))?", low)
        if o_m and o_m.group(1) != groupby_col:
            cand = o_m.group(1)
            if schema:
                c = schema.find_column(cand)
                order_col = c.name if c else cand
            else:
                order_col = cand
            if o_m.group(2):
                order_dir = "ASC" if o_m.group(2).lower() == "asc" else "DESC"

        if not order_col and limit_val > 0:
            if agg_col:
                order_col = agg_col
            elif schema:
                for c in schema.columns:
                    if c.name.lower() in low:
                        order_col = c.name
                        break

        # 6. Projections
        if groupby_col:
            referenced_cols.append(groupby_col)
            if agg_func:
                if agg_func == "COUNT":
                    select_clause = f"{groupby_col}, COUNT(*) AS count"
                else:
                    target = agg_col if agg_col else "*"
                    if agg_col:
                        referenced_cols.append(agg_col)
                    select_clause = f"{groupby_col}, {agg_func}({target}) AS {agg_func.lower()}_{target}"
            else:
                select_clause = groupby_col
        elif agg_func:
            if agg_func == "COUNT":
                select_clause = "COUNT(*)"
            else:
                target = agg_col if agg_col else "*"
                if agg_col:
                    referenced_cols.append(agg_col)
                select_clause = f"{agg_func}({target}) AS {agg_func.lower()}_{target}"
        else:
            proj_cols = []
            if schema:
                for c in schema.columns:
                    if c.name.lower() in low:
                        proj_cols.append(c.name)
                        referenced_cols.append(c.name)
            if proj_cols:
                select_clause = ", ".join(proj_cols)
            else:
                select_clause = "*"

        sql_parts = [f"SELECT {select_clause} FROM {table_name}"]
        if where_clause:
            sql_parts.append(f"WHERE {where_clause}")
        if groupby_col:
            sql_parts.append(f"GROUP BY {groupby_col}")
        if order_col:
            sql_parts.append(f"ORDER BY {order_col} {order_dir}")
        if limit_val > 0:
            sql_parts.append(f"LIMIT {limit_val}")

        generated_sql = " ".join(sql_parts)
        row_cnt = schema.row_count if schema else 10000
        cost_ms = self.estimate_plan_cost_ms(generated_sql, row_cnt)

        plan_parts = [f"Scan[{table_name}]"]
        if where_clause:
            plan_parts.append(f"Filter[{where_clause}]")
        if groupby_col:
            plan_parts.append(f"HashAggregate[{groupby_col}]")
        if order_col:
            plan_parts.append(f"TopK[{order_col} {order_dir}]")
        plan_explanation = " -> ".join(plan_parts)

        return NLQResult(
            raw_query=prompt,
            generated_sql=generated_sql,
            primary_table=table_name,
            referenced_columns=list(set(referenced_cols)),
            plan_explanation=plan_explanation,
            estimated_cost_ms=cost_ms,
            confidence_score=0.95,
            is_valid=True
        )

    def explain(self, result: NLQResult) -> str:
        return (f"OpenKL NLQ Execution Plan Explanation:\n"
                f"-------------------------------------\n"
                f"Original Prompt: \"{result.raw_query}\"\n"
                f"Generated SQL:   {result.generated_sql}\n"
                f"Target Table:    {result.primary_table}\n"
                f"Estimated Cost:  {result.estimated_cost_ms:.3f} ms\n"
                f"Confidence:      {int(result.confidence_score * 100)}%\n"
                f"Plan Details:    {result.plan_explanation}\n")


class NLQAccessor:
    """df.nlq accessor for natural language queries directly over DataFrame."""

    def __init__(self, df: DataFrame):
        self._df = df
        self._translator = NLQTranslator()

    def __call__(self, prompt: str) -> DataFrame:
        from ..analytics.sql import sql
        ctx = SchemaContext()
        ctx.register_table("df", self._df)
        res = self._translator.translate(prompt, ctx, default_table="df")
        if not res.is_valid:
            raise ValueError(f"NLQ translation failed: {res.error_message}")
        # Execute generated SQL with df passed as keyword argument
        return sql(res.generated_sql, df=self._df)

    def explain(self, prompt: str) -> str:
        ctx = SchemaContext()
        ctx.register_table("df", self._df)
        res = self._translator.translate(prompt, ctx, default_table="df")
        return self._translator.explain(res)

    def to_sql(self, prompt: str) -> str:
        ctx = SchemaContext()
        ctx.register_table("df", self._df)
        res = self._translator.translate(prompt, ctx, default_table="df")
        return res.generated_sql


def nlq(prompt: str, context: Optional[Union[Dict[str, DataFrame], SchemaContext]] = None) -> DataFrame:
    """Execute natural language query over one or more DataFrames."""
    from ..analytics.sql import sql
    scope = {}
    schema_ctx = SchemaContext()

    if isinstance(context, dict):
        scope = context
        for name, table_df in context.items():
            schema_ctx.register_table(name, table_df)
    elif isinstance(context, SchemaContext):
        schema_ctx = context

    translator = NLQTranslator()
    res = translator.translate(prompt, schema_ctx)
    if not res.is_valid:
        raise ValueError(f"NLQ translation failed: {res.error_message}")

    return sql(res.generated_sql, **scope)
