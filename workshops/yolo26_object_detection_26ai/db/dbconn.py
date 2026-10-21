"""Connection helper for Oracle AI Database 26ai (Autonomous AI Database or a local Free container).

Environment variables:
  DB_USER       schema user (default: yolo26)
  DB_PASSWORD   password (required)
  DB_DSN        easy-connect string or TNS alias, e.g.
                  Autonomous (TLS, no wallet):  tcps://adb.<region>.oraclecloud.com:1522/<service>_high.adb.oraclecloud.com
                  Local Free container:         localhost:15210/FREEPDB1
  DB_WALLET_DIR       optional: unzipped wallet folder (mTLS connections / TNS alias from tnsnames.ora)
  DB_WALLET_PASSWORD  optional: wallet password
python-oracledb runs in thin mode, so no Oracle Client install is needed.
"""
from __future__ import annotations

import os
import sys

import oracledb


def connect() -> oracledb.Connection:
    password = os.environ.get("DB_PASSWORD")
    dsn = os.environ.get("DB_DSN")
    if not password or not dsn:
        sys.exit("set DB_PASSWORD and DB_DSN (see db/dbconn.py for examples); never put them in a file you commit")
    kwargs = dict(user=os.environ.get("DB_USER", "yolo26"), password=password, dsn=dsn)
    wallet = os.environ.get("DB_WALLET_DIR")
    if wallet:
        kwargs.update(config_dir=wallet, wallet_location=wallet, wallet_password=os.environ.get("DB_WALLET_PASSWORD"))
    return oracledb.connect(**kwargs)
