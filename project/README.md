# WhatsApp Chat Analyzer (Steps 1-4)

Parses an exported WhatsApp chat into a clean pandas DataFrame, ready for the
sentiment (Step 6) and emotion (Step 7) modules.

| Step | What | Where |
| --- | --- | --- |
| 1 | Load the exported `.txt` | `load_chat_text()` / upload in `app.py` |
| 2 | Parse with regex (date, time, sender, message) | `parse_chat_file()` |
| 3 | Preprocess (system, media, links, deleted) | `preprocess_chat_dataframe()` |
| 4 | Structure into the final DataFrame | same function, 12-column schema |

## Setup

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

## How to add your chat `.txt`

1. **Export it from WhatsApp.**
   - Android: open the chat, tap the three dots, *More*, *Export chat*, choose **Without media**.
   - iPhone: open the chat, tap the contact or group name, *Export Chat*, choose **Without Media**.
2. You get a `.txt` file (iPhone may give a `.zip`, unzip it first). Send it to your computer.
3. Use it one of two ways:

**A. In the dashboard (easiest)**

```bash
streamlit run app.py
```

Click **Browse files** in the sidebar and pick the `.txt`.

**B. From the command line**

Copy the file into `data/raw/`, then:

```bash
python run_parser.py data/raw/my_chat.txt
```

The result is saved to `data/processed/my_chat.csv`.

**C. From your own Python code**

```python
from modules.chat_parser import process_chat
df = process_chat("data/raw/my_chat.txt")
```

> Your chat is personal data. `data/raw/` and `data/processed/` are in
> `.gitignore`, so real chats are not committed by accident.

## Output columns

`date, time, year, month, day, day_name, hour, user, message, clean_text, is_media, has_link`
plus `is_deleted`. System notifications have `user == "System"`.
Rows with an empty `clean_text` (media, deleted, system) should be dropped
before running a sentiment or emotion model.

## Tests

```bash
python -m pytest -q
```

The tests build their own tiny chats inside the test file, so no sample chat is needed.

## Known limits

- System-message and media detection use English phrases only.
- If every date in a file is ambiguous (like 05/12/2026) the parser assumes day-first.
