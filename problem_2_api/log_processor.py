"""
Refactored log processor for large transaction log files.

The original code used f.readlines() which loads the entire file into memory.
That works fine for small files but crashes with OOM errors on 50GB+ logs.

Fix: use a generator to stream the file line by line so memory usage stays
constant regardless of file size.

Complexity:
    Legacy  -> Time: O(n), Space: O(n)  # entire file loaded into RAM
    Rewrite -> Time: O(n), Space: O(k)  # k = flagged records only (k << n)
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Generator

from loguru import logger


# column positions in the CSV log format
# FORMAT: STATUS,USER_ID,AMOUNT,TIMESTAMP
COL_STATUS = 0
COL_USER_ID = 1
COL_AMOUNT = 2
MIN_COLS = 3
AMOUNT_THRESHOLD = 10_000.0


@dataclass
class Transaction:
    user_id: str
    amount: float
    status: str = "flagged"

    def to_dict(self):
        return {
            "user": self.user_id,
            "amount": self.amount,
            "status": self.status,
        }


class LogProcessor:
    """Streams a log file and extracts high-value error transactions."""

    def __init__(self, file_path: str | Path):
        self.path = Path(file_path)
        if not self.path.exists():
            raise FileNotFoundError(f"File not found: {self.path}")

    def _read_lines(self) -> Generator[str, None, None]:
        # using a context manager so the file always gets closed properly
        # yielding one line at a time keeps memory at O(1) per iteration
        with open(self.path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                yield line.strip()

    def _parse(self, line: str, line_num: int) -> Transaction | None:
        # skip lines that aren't errors
        if "ERROR" not in line:
            return None

        parts = line.split(",")

        if len(parts) < MIN_COLS:
            logger.warning(f"Line {line_num}: not enough columns, skipping")
            return None

        try:
            user_id = parts[COL_USER_ID].strip()
            amount = float(parts[COL_AMOUNT].strip())
        except ValueError:
            logger.warning(f"Line {line_num}: could not parse amount, skipping")
            return None

        if amount > AMOUNT_THRESHOLD:
            return Transaction(user_id=user_id, amount=amount)

        return None

    def process(self) -> Generator[Transaction, None, None]:
        """Yields flagged transactions one at a time."""
        logger.info(f"Processing: {self.path}")
        flagged = 0

        for line_num, line in enumerate(self._read_lines(), start=1):
            result = self._parse(line, line_num)
            if result:
                flagged += 1
                yield result

        logger.info(f"Done — {flagged} transactions flagged")

    def get_results(self) -> list[dict]:
        """Returns all flagged transactions as a list of dicts."""
        return [t.to_dict() for t in self.process()]