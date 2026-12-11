"""Download the public data set into data/."""
from pathlib import Path
from urllib.request import urlretrieve

DATA = Path(__file__).resolve().parent / "data"
BASE = "https://raw.githubusercontent.com/PolyAI-LDN/task-specific-datasets/master/banking_data"

DATA.mkdir(exist_ok=True)
for name in ("train.csv", "test.csv"):
    urlretrieve(f"{BASE}/{name}", DATA / name)
