#!/usr/bin/env python3
"""Optional: ask an OCI Generative AI chat model to write a short compliance report from the stored detections.

  export GENAI_REGION=us-chicago-1  GENAI_MODEL=<chat model id from the OCI console>  GENAI_API_KEY=sk-...
  python db/genai_summary.py            # call the model
  python db/genai_summary.py --dry-run  # only print the facts + prompt that would be sent

Uses OCI Generative AI's OpenAI-compatible endpoint (https://inference.generativeai.<region>.oci.oraclecloud.com/openai/v1)
through the standard library only. Only aggregated numbers leave the database, never images.
Override the endpoint with GENAI_BASE_URL (for a proxy or a test server).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request

from dbconn import connect


def facts() -> dict:
    with connect() as conn, conn.cursor() as cur:
        cur.execute("select count(*) from frames")
        n_frames = cur.fetchone()[0]
        cur.execute("select class_name, count(*), round(avg(confidence), 3) from detections group by class_name order by 1")
        per_class = [{"class": c, "boxes": n, "avg_confidence": float(p)} for c, n, p in cur]
        cur.execute("select count(*) from frame_compliance where no_mask_count > 0")
        frames_violating = cur.fetchone()[0]
        cur.execute("select count(*) from frame_compliance where people_count > 0")
        frames_people = cur.fetchone()[0]
        cur.execute("select round(avg(compliance_pct), 1) from frame_compliance where people_count > 0")
        avg_pct = cur.fetchone()[0]
        cur.execute("select count(*) from detections where confidence < 0.5")
        low_conf = cur.fetchone()[0]
    return {"frames_processed": n_frames, "frames_with_people": frames_people,
            "frames_with_at_least_one_person_without_mask": frames_violating,
            "average_mask_compliance_percent": float(avg_pct) if avg_pct is not None else None,
            "detections_below_0.5_confidence": low_conf, "per_class": per_class}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    data = facts()
    prompt = ("You are a workplace-safety analyst. Using ONLY these numbers from a camera-based mask/PPE "
              "detector, write a 4-sentence summary for a site manager, including one caveat about detector "
              "confidence. Do not invent numbers.\n\n" + json.dumps(data, indent=2))
    if a.dry_run:
        print(prompt)
        return
    key, model = os.environ.get("GENAI_API_KEY"), os.environ.get("GENAI_MODEL")
    base = os.environ.get("GENAI_BASE_URL") or (
        f"https://inference.generativeai.{os.environ['GENAI_REGION']}.oci.oraclecloud.com/openai/v1"
        if os.environ.get("GENAI_REGION") else None)
    if not (key and model and base):
        sys.exit("set GENAI_API_KEY, GENAI_MODEL and GENAI_REGION (or GENAI_BASE_URL); or use --dry-run")
    req = urllib.request.Request(
        base.rstrip("/") + "/chat/completions",
        data=json.dumps({"model": model, "messages": [{"role": "user", "content": prompt}], "temperature": 0.2}).encode(),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}"})
    try:
        with urllib.request.urlopen(req, timeout=90) as r:
            print(json.load(r)["choices"][0]["message"]["content"].strip())
    except urllib.error.HTTPError as e:
        sys.exit(f"GenAI request failed: HTTP {e.code} {e.read().decode(errors='replace')[:300]}")


if __name__ == "__main__":
    main()
