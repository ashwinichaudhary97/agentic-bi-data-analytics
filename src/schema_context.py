import csv
import sqlite3
from contextlib import closing
from functools import lru_cache


def clean_text(value):
    return " ".join((value or "").split())


def read_descriptions(path):
    if not path.exists():
        return {}

    for encoding in ("utf-8-sig", "cp1252", "latin-1"):
        try:
            with path.open(encoding=encoding, newline="") as file:
                rows = list(csv.DictReader(file))
            break
        except UnicodeDecodeError:
            continue

    descriptions = {}

    for row in rows:
        name = clean_text(row.get("original_column_name"))

        if name:
            descriptions[name.casefold()] = row

    return descriptions


def describe_column(name, metadata):
    parts = []
    seen = {name.casefold(), "", "none", "null", "nan", "unuseful", "n/a"}

    for field, label in (
        ("column_name", "Name"),
        ("column_description", "Description"),
        ("value_description", "Values"),
    ):
        value = clean_text(metadata.get(field))
        normalized = value.casefold()

        if normalized not in seen:
            parts.append(f"{label}: {value}")
            seen.add(normalized)

    return "; ".join(parts)


@lru_cache(maxsize=16)
def get_enriched_schema(db_path):
    uri = db_path.resolve().as_uri() + "?mode=ro"

    description_files = {
        path.stem.casefold(): path
        for path in (db_path.parent / "database_description").glob("*.csv")
    }

    sections = []

    with closing(sqlite3.connect(uri, uri=True)) as conn:
        tables = conn.execute(
            "SELECT name FROM sqlite_master "
            "WHERE type = 'table' AND name NOT LIKE 'sqlite_%' "
            "ORDER BY name"
        ).fetchall()

        for (table,) in tables:
            description_path = description_files.get(table.casefold())

            metadata = read_descriptions(description_path) if description_path else {}

            columns = conn.execute(
                "SELECT name, type, pk FROM pragma_table_info(?)",
                (table,),
            ).fetchall()

            lines = [f'Table "{table}":']

            for name, dtype, pk in columns:
                line = f'  "{name}" {dtype}'

                if pk:
                    line += f" [PRIMARY KEY POSITION {pk}]"

                description = describe_column(
                    name,
                    metadata.get(name.casefold(), {}),
                )

                if description:
                    line += f" -- {description}"

                lines.append(line)

            foreign_keys = conn.execute(
                'SELECT id, seq, "table", "from", "to" '
                "FROM pragma_foreign_key_list(?) "
                "ORDER BY id, seq",
                (table,),
            ).fetchall()

            relationships = {}

            for key_id, _, target, source_col, target_col in foreign_keys:
                group = relationships.setdefault(key_id, (target, [], []))
                group[1].append(f'"{source_col}"')
                group[2].append(f'"{target_col}"' if target_col else "PRIMARY KEY")

            for target, source_cols, target_cols in relationships.values():
                source = ", ".join(source_cols)
                destination = ", ".join(target_cols)

                lines.append(f'  FOREIGN KEY ({source}) REFERENCES "{target}" ({destination})')

            sections.append("\n".join(lines))

    return "\n\n".join(sections)
