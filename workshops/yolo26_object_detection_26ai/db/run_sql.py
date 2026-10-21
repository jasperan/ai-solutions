#!/usr/bin/env python3
"""Run a .sql file with python-oracledb and print query results.

  python db/run_sql.py db/analytics_queries.sql
  python db/run_sql.py db/schema.sql --define DIM=256

Statements end with ';' at the end of a line. Lines starting with '--' are comments; '-- show' before a
statement prints its result rows. '{{NAME}}' placeholders are replaced from --define. Stops at the first error
unless --keep-going. (In Autonomous AI Database you can also paste the files into Database Actions > SQL.)
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import oracledb

from dbconn import connect


def statements(text: str):
    buf, show = [], False
    for line in text.splitlines():
        s = line.strip()
        if s.startswith("--"):
            show = show or s.lower() == "-- show"
            if not buf:
                continue
        if not buf and not s:
            continue
        buf.append(line)
        if s.endswith(";"):
            yield "\n".join(buf).rstrip().rstrip(";"), show
            buf, show = [], False
    if "".join(buf).strip():
        yield "\n".join(buf).rstrip().rstrip(";"), show


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file", type=Path)
    ap.add_argument("--define", action="append", default=[], metavar="NAME=VALUE")
    ap.add_argument("--keep-going", action="store_true")
    a = ap.parse_args()
    text = a.file.read_text()
    for d in a.define:
        k, v = d.split("=", 1)
        text = text.replace("{{" + k + "}}", v)
    left = re.findall(r"\{\{(\w+)\}\}", text)
    if left:
        sys.exit(f"undefined placeholders: {sorted(set(left))} (use --define NAME=VALUE)")
    with connect() as conn, conn.cursor() as cur:
        for sql, show in statements(text):
            head = " ".join(sql.split())[:90]
            try:
                cur.execute(sql)
                if cur.description and show:
                    cols = [c[0] for c in cur.description]
                    rows = cur.fetchall()
                    print(f"\n> {head}\n  " + " | ".join(cols))
                    for r in rows:
                        print("  " + " | ".join("" if v is None else str(v) for v in r))
                else:
                    print(f"ok: {head}")
            except oracledb.DatabaseError as e:
                print(f"FAILED: {head}\n  {e}", file=sys.stderr)
                if not a.keep_going:
                    sys.exit(1)
        conn.commit()


if __name__ == "__main__":
    main()
