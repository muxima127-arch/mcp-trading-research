"""Generate data/sample_ohlcv.csv: SYNTHETIC daily candles (seeded random walk, not market data).

Run:  python scripts/generate_sample_data.py
"""

from __future__ import annotations

import csv
import random
from datetime import date, timedelta
from pathlib import Path

OUT = Path(__file__).resolve().parent.parent / "data" / "sample_ohlcv.csv"


def main() -> None:
    rng = random.Random(42)
    price = 100.0
    day = date(2024, 1, 1)
    rows: list[list[str]] = []
    for i in range(250):
        # slow sine-like drift regime so SMA crossovers actually occur
        drift = 0.004 * (1 if (i // 50) % 2 == 0 else -1)
        open_ = price * (1 + rng.gauss(0, 0.003))
        close = open_ * (1 + drift + rng.gauss(0, 0.012))
        high = max(open_, close) * (1 + abs(rng.gauss(0, 0.004)))
        low = min(open_, close) * (1 - abs(rng.gauss(0, 0.004)))
        volume = int(rng.uniform(8_000, 20_000))
        rows.append(
            [
                (day + timedelta(days=i)).isoformat(),
                f"{open_:.2f}",
                f"{high:.2f}",
                f"{low:.2f}",
                f"{close:.2f}",
                str(volume),
            ]
        )
        price = close
    OUT.parent.mkdir(parents=True, exist_ok=True)
    with OUT.open("w", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["timestamp", "open", "high", "low", "close", "volume"])
        writer.writerows(rows)
    print(f"wrote {len(rows)} rows to {OUT}")


if __name__ == "__main__":
    main()
