"""Recollect a completed window for comparison only. No credentials or writes."""
from datetime import datetime
from hashlib import sha256
import json
from pathlib import Path
import sys

from run import now, publication_day, slot
from sources import HERE, collect


def compare(archived, current):
    def index(rows):
        return {(r["source"],r["id"]):
                (r["digest"] if "digest" in r else sha256(r["body"].encode()).hexdigest())
                for r in rows}
    old, new = index(archived), index(current)
    if len(old) != len(archived) or len(new) != len(current) or not new:
        raise ValueError("Empty result or duplicate posting identities")
    common = old.keys() & new.keys()
    same = sum(old[k] == new[k] for k in common)
    return (f"Rescan found {len(new)} jobs. Compared with {len(old)} archived jobs, "
            f"{same} unchanged, {len(common)-same} changed, "
            f"{len(new)-len(common)} only in rescan, {len(old)-len(common)} only in archive. "
            "Zero DeepSeek requests. Published snapshot preserved.")


if __name__ == "__main__":
    instant = now()
    end = slot(instant)
    path = Path(sys.argv[1])
    if path.name != publication_day(instant) + ".json":
        raise ValueError("Expected the current scheduled Sunday")
    data = json.loads(path.read_text())
    if datetime.fromisoformat(data["end"]) != end:
        raise ValueError("Wrong archive cutoff")
    plan = json.loads((HERE / "plan.json").read_text())
    if data["quotas"] != plan["quotas"]:
        raise ValueError("Archive used different country quotas")
    jobs, failed = collect(plan, end)
    print("::notice::" + compare(data["jobs"], jobs) + f" Unavailable boards: {failed}.")
