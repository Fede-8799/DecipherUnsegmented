"""Choose the highest dev MRR, breaking ties by Top 10 then original weight."""
import json
import sys
from pathlib import Path

def criterion(weight):
    row = json.loads((Path(sys.argv[1]) / f"regularizer-{weight}.json").read_text())
    return row["full"]["mrr"], row["full"]["hits"]["10"], weight

print(max((100, 10, 0), key=criterion))
