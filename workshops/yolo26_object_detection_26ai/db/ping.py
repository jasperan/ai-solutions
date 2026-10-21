#!/usr/bin/env python3
"""Check the database connection and that this database supports AI Vector Search."""
from __future__ import annotations

from dbconn import connect

with connect() as conn, conn.cursor() as cur:
    cur.execute("select banner_full from v$version")
    print(cur.fetchone()[0].strip())
    cur.execute("select user from dual")
    print("connected as:", cur.fetchone()[0])
    cur.execute("select vector_distance(to_vector('[1,0]'), to_vector('[0,1]'), cosine) from dual")
    print("AI Vector Search works, cosine distance of two orthogonal vectors =", cur.fetchone()[0])
