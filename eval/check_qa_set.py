"""
Check eval/qa_set.json against the lease PDFs. No model or network calls.

Every item carries an `evidence` quote. This script confirms the quote appears
verbatim (ignoring whitespace differences) on the stated page of the stated
lease, so each ground truth can be traced to the text.

Usage: python eval/check_qa_set.py
"""

import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from LeaseRAG import load_pages  # noqa: E402


def squash(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def main() -> int:
    items = json.loads((ROOT / "eval" / "qa_set.json").read_text())
    pages = {}
    failures = 0
    for item in items:
        lease = item["lease"]
        if lease not in pages:
            pages[lease] = {
                p.metadata["page_number"]: squash(p.page_content)
                for p in load_pages(str(ROOT / lease))
            }
        page_text = pages[lease].get(item["page"], "")
        if squash(item["evidence"]) not in page_text:
            failures += 1
            print(f"FAIL {item['id']}: evidence not found on page {item['page']} of {lease}")
    ids = [i["id"] for i in items]
    if len(ids) != len(set(ids)):
        failures += 1
        print("FAIL: duplicate ids")
    print(f"{len(items)} items checked, {failures} failure(s)")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
