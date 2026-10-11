"""
run_parser.py  -  command line version of Steps 1-4 (no browser needed).

Usage:
    python run_parser.py data/raw/my_chat.txt
    python run_parser.py data/raw/my_chat.txt --out data/processed/my_chat.csv
"""
import argparse
from pathlib import Path

from modules.chat_parser import process_chat


def main():
    ap = argparse.ArgumentParser(description="Parse a WhatsApp export into a CSV.")
    ap.add_argument("chat", help="path to the exported .txt file")
    ap.add_argument("--out", help="where to save the CSV (default: data/processed/<name>.csv)")
    args = ap.parse_args()

    df = process_chat(args.chat)

    out = Path(args.out) if args.out else Path("data/processed") / (Path(args.chat).stem + ".csv")
    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)

    people = df.loc[df["user"] != "System", "user"].nunique()
    print(f"{len(df)} messages, {people} participants -> {out}")
    print(f"media: {int(df['is_media'].sum())}, links: {int(df['has_link'].sum())}, "
          f"deleted: {int(df['is_deleted'].sum())}")


if __name__ == "__main__":
    main()
