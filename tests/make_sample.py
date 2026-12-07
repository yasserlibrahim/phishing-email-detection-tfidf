"""Write a small fake dataset to data/raw/meajor.csv for testing the code.

The emails are made up; this only checks that the pipeline runs.
"""
import random

import pandas as pd

from src import config

PHISH = ["Your account is locked, verify your password at [URL] now",
         "Urgent: confirm your bank details to avoid suspension [URL]",
         "You won a prize! Click [URL] to claim before midnight",
         "Security alert: unusual sign-in, reset password here [URL]"]
LEGIT = ["Meeting moved to 3pm tomorrow, see agenda attached",
         "Thanks for the notes from class, see you Monday",
         "Your order has shipped and will arrive Thursday",
         "Reminder: team lunch on Friday at noon"]


def make(n=600, seed=config.SEED):
    """Build n fake rows with a little noise and some duplicates."""
    rng = random.Random(seed)
    rows = []
    for i in range(n):
        phish = rng.random() < 0.4
        pool = PHISH if phish else LEGIT
        # Join two sentences (one from the other class 15% of the time)
        other = LEGIT if phish else PHISH
        second = rng.choice(other if rng.random() < 0.15 else pool)
        base = f"{rng.choice(pool)}. {second}"
        text = f"{base} ref {rng.randint(1, 50)}"   # near-duplicates
        rows.append({"text": text, "label": int(phish),
                     "source": rng.choice(["src_a", "src_b", "src_c"])})
    rows += rows[:20]                                 # exact duplicates
    return pd.DataFrame(rows)


if __name__ == "__main__":
    config.RAW_CSV.parent.mkdir(parents=True, exist_ok=True)
    make().to_csv(config.RAW_CSV, index=False)
    print(f"Wrote sample data to {config.RAW_CSV}")
