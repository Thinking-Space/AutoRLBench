import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from env.sql_reward import extract_sql, score_sql_response


def test_sql_extraction_and_gold_scoring():
    data_dir = ROOT / "data"
    heldout_tasks = [
        json.loads(line)
        for line in (data_dir / "heldout.jsonl").read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    db_root = data_dir / "dbs"
    assert len(heldout_tasks) > 0

    sample = heldout_tasks[0]
    fenced = f"```sql\n{sample['gold_sql']}\n```"
    assert extract_sql(fenced) == sample["gold_sql"]

    reward, exact = score_sql_response(
        fenced, db_root, sample["db_id"], sample["gold_sql"], sample["db_snapshots"]
    )
    assert exact is True and reward == 1.0
