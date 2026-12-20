"""Rebuild amazon-books-reviews.csv from the public Amazon Reviews 2023 dataset.

Source: the Books category of Amazon Reviews 2023 (McAuley Lab), hosted on
HuggingFace. The script reads that file as a stream and stops as soon as every
star rating has enough reviews, so it downloads only a fraction of the 20 GB
file. Expect a few minutes and a few hundred MB of traffic on a normal
connection.

What it keeps, in the same order as the source file:
  - reviews of at least 120 words,
  - balanced at 4,000 per star rating,
  - HTML removed and whitespace collapsed,
  - sentences that state the rating out loud ("I give it five stars") dropped,
    so the star rating cannot leak into the text.

Output: amazon-books-reviews.csv with two columns, rating (1-5) and text.

Usage:
    python download_data.py
    python download_data.py --out my-reviews.csv --per-rating 2000
"""

import argparse
import csv
import html
import json
import re
import sys
import time
import urllib.request

URL = (
    "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023"
    "/resolve/main/raw/review_categories/Books.jsonl"
)

MIN_WORDS = 120

# A rating word or digit 1-5, optionally a half, followed by "star" or "stars",
# or written as a fraction such as "4/5".
RATING_SENTENCE = re.compile(
    r"\b(?:[1-5](?:\.5)?|one|two|three|four|five)\s*(?:out\s+of\s+5\s*)?stars?\b"
    r"|\b[1-5](?:\.5)?\s*/\s*5\b",
    re.IGNORECASE,
)


def clean_html(text):
    """Turn a raw review into plain single-spaced text."""
    text = html.unescape(text)
    text = re.sub(r"<br\s*/?>", " ", text, flags=re.IGNORECASE)
    text = re.sub(r"<[^>]+>", " ", text)
    text = html.unescape(text)
    return re.sub(r"\s+", " ", text).strip()


def drop_rating_sentences(text):
    """Remove whole sentences that mention the star rating."""
    sentences = re.split(r"(?<=[.!?])\s+", text)
    kept = [s for s in sentences if not RATING_SENTENCE.search(s)]
    return re.sub(r"\s+", " ", " ".join(kept)).strip()


def word_count(text):
    return len(text.split())


def stream_lines(url, stats, chunk_size=1 << 20):
    """Yield decoded lines from a URL without downloading the whole file."""
    request = urllib.request.Request(url, headers={"User-Agent": "download-data/1.0"})
    with urllib.request.urlopen(request, timeout=120) as response:
        pending = b""
        while True:
            chunk = response.read(chunk_size)
            if not chunk:
                break
            stats["bytes"] = stats.get("bytes", 0) + len(chunk)
            pending += chunk
            while True:
                newline = pending.find(b"\n")
                if newline < 0:
                    break
                line, pending = pending[:newline], pending[newline + 1 :]
                if line.strip():
                    yield line.decode("utf-8")
        if pending.strip():
            yield pending.decode("utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="amazon-books-reviews.csv")
    parser.add_argument("--per-rating", type=int, default=4000)
    parser.add_argument("--url", default=URL)
    args = parser.parse_args()

    buckets = {rating: [] for rating in range(1, 6)}
    stats = {"bytes": 0}
    seen = 0
    started = time.time()

    print(f"Reading {args.url}")
    for line in stream_lines(args.url, stats):
        seen += 1
        if seen % 50000 == 0:
            done = sum(len(b) for b in buckets.values())
            print(
                f"  {seen:,} reviews read ({stats['bytes'] / 1e6:.0f} MB), "
                f"{done:,} kept, {time.time() - started:.0f}s",
                file=sys.stderr,
            )
        try:
            review = json.loads(line)
        except json.JSONDecodeError:
            continue

        rating = review.get("rating")
        text = review.get("text") or ""
        if rating not in (1, 2, 3, 4, 5):
            continue
        rating = int(rating)
        bucket = buckets[rating]
        if len(bucket) >= args.per_rating:
            if all(len(b) >= args.per_rating for b in buckets.values()):
                break
            continue

        text = clean_html(text)
        if word_count(text) < MIN_WORDS:
            continue
        text = drop_rating_sentences(text)
        # A review can fall under 120 words once its rating sentence is gone.
        if word_count(text) < MIN_WORDS:
            continue
        bucket.append(text)

    rows = []
    for rating in range(1, 6):
        for text in buckets[rating][: args.per_rating]:
            rows.append((rating, text))

    with open(args.out, "w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["rating", "text"])
        writer.writerows(rows)

    elapsed = time.time() - started
    print(
        f"Wrote {len(rows):,} reviews to {args.out} from {seen:,} source "
        f"reviews ({stats['bytes'] / 1e6:.0f} MB read) in {elapsed / 60:.1f} min"
    )
    for rating in range(1, 6):
        print(f"  {rating} star: {len(buckets[rating][: args.per_rating]):,}")


if __name__ == "__main__":
    main()
