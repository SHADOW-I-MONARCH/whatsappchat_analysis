# WhatsApp Chat Analysis with Sentiment Analysis and Emotion Detection

An end-to-end Natural Language Processing (NLP) and data analytics platform that transforms exported WhatsApp conversations into interactive statistical, temporal, linguistic, sentiment, and emotional intelligence through a modern Streamlit dashboard.

---

## 📌 Project Overview

This project provides automated analytics for exported WhatsApp chats (`.txt` or `.zip`). It processes unstructured conversation transcripts, handles real-world WhatsApp export idiosyncrasies (invisible directional Unicode marks, multi-line continuations, system notifications, media placeholders), and generates rich analytical visualizations and deep NLP insights.

### Key Capabilities:
* **Conversational Parsing (Preserved & Enhanced):** Robust regex parsing for Android and iOS formats, auto-detecting timestamp layouts, 12h/24h clocks, and ambiguous date formats (`DD/MM/YYYY` vs `MM/DD/YYYY`).
* **Descriptive Statistics:** Total messages, human participation ratio, word counts, shared links, media placeholders, active day counts, and average words per message.
* **Temporal & Activity Dynamics:** Daily and monthly activity trajectories, 24-hour frequency distributions, day-of-week volume, and a cross-tabulated Day-vs-Hour activity heatmap.
* **Linguistic & Emoji Intelligence:** Stopword-filtered word frequency rankings, conversational WordClouds, Unicode-aware compound emoji analysis (handling skin tone modifiers and Zero-Width-Joiner / ZWJ sequences).
* **Sentiment Analysis:** Message-level classification into **Positive**, **Negative**, and **Neutral** using fine-tuned Hugging Face transformer models with model confidence tracking.
* **Emotion Detection:** Emotion mapping into 8 user-facing categories (**Joy**, **Sadness**, **Anger**, **Fear**, **Surprise**, **Love**, **Gratitude**, **Neutral**).
* **Interactive Message Explorer:** Searchable, multi-filter message table with keyword lookup.
* **Export & Reporting:** One-click CSV dataset downloads and formal, publication-ready PDF analytical reports.

---

## 🛠️ Technology Stack

| Layer | Technologies |
| :--- | :--- |
| **Language** | Python 3.10+ |
| **Data & Computation** | Pandas, NumPy |
| **Visualizations** | Plotly Express & Graph Objects, WordCloud |
| **Linguistic / Unicode** | `emoji` (Unicode 15.0+ aware), Custom Regex normalizers |
| **NLP & Deep Learning** | Hugging Face Transformers (`cardiffnlp/twitter-roberta-base-sentiment-latest`, `bhadresh-psavani/distilbert-base-uncased-emotion`), PyTorch |
| **Dashboard** | Streamlit |
| **Reporting** | FPDF2 |
| **Testing** | Pytest |

Designed to run smoothly on standard laptops (e.g. 8 GB RAM, CPU inference) with lazy loading, batched prediction, and computation caching.

---

## 📂 Project Structure

```text
whatsappchat_analysis/
├── project/
│   ├── modules/
│   │   ├── __init__.py          # Unified module exports
│   │   ├── chat_parser.py       # Core WhatsApp export parsing (Steps 1-4)
│   │   ├── preprocessing.py     # Enrichment, normalization & unified filtering
│   │   ├── statistics.py        # Overall descriptive metrics & KPIs
│   │   ├── activity.py          # Temporal, hourly, weekday & heatmap calculations
│   │   ├── words.py             # Word extraction, stopwords & WordCloud
│   │   ├── emojis.py            # Unicode-aware emoji extraction & analytics
│   │   ├── sentiment.py         # Hugging Face sentiment pipeline with fallback
│   │   ├── emotion.py           # Hugging Face emotion pipeline with taxonomy mapping
│   │   ├── visualization.py     # Reusable, themed Plotly interactive charts
│   │   └── reporting.py         # CSV serializations & PDF report generation
│   ├── tests/
│   │   ├── test_chat_parser.py  # 18 parser & format test cases
│   │   ├── test_analytics.py    # Preprocessing, stats, activity & words tests
│   │   ├── test_nlp.py          # Sentiment, emotion & fallback tests
│   │   └── test_reporting.py    # CSV & PDF export tests
│   ├── app.py                   # Full interactive Streamlit dashboard
│   ├── run_parser.py            # Command-line utility to convert .txt to .csv
│   ├── requirements.txt         # Project dependencies
│   └── README.md                # Project documentation
└── README.md                    # Root documentation
```

---

## 🚀 Setup & Installation

### 1. Prerequisites
* Python 3.10 or higher.
* Recommended: Virtual environment (`venv` or `conda`).

### 2. Environment Setup

```bash
# Clone or navigate to the project directory
cd "whatsappchat_analysis/project"

# Create a virtual environment
python -m venv .venv

# Activate the virtual environment:
# Windows (PowerShell):
.venv\Scripts\Activate.ps1
# Linux / macOS:
source .venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

---

## 📱 How to Export Your WhatsApp Chat

1. **On Android:**
   * Open the desired chat (individual or group).
   * Tap the **three dots (⋮)** in the top right $\rightarrow$ **More** $\rightarrow$ **Export chat**.
   * Select **Without Media**.
   * Send or save the `.txt` file to your computer.

2. **On iPhone (iOS):**
   * Open the chat and tap the participant or group header at the top.
   * Scroll down and tap **Export Chat**.
   * Choose **Without Media**.
   * AirDrop, email, or save the resulting `.zip` or `_chat.txt` to your computer.

---

## 💻 Running the Application

### Option A: Interactive Web Dashboard (Recommended)

From the `project` directory:

```bash
streamlit run app.py
```

The app will launch in your default web browser (default: `http://localhost:8501`).
* **Upload Chat:** Drag and drop your exported `.txt` or `.zip` file into the sidebar uploader.
* **Instant Demo:** Click **🧪 Sample Chat** in the sidebar to immediately explore the dashboard with pre-loaded demo data.
* **Run NLP:** Click **Run Sentiment** or **Run Emotion** in the sidebar to execute inference.

### Option B: Command-Line Interface (CLI)

To parse a chat directly into a structured CSV without launching the browser:

```bash
python run_parser.py "path/to/exported_chat.txt"
```

The structured output is saved to `data/processed/<chat_name>.csv`. Specify a custom destination with `--out`:

```bash
python run_parser.py "path/to/exported_chat.txt" --out "my_results.csv"
```

---

## 🧠 NLP Models & Classification Details

### Sentiment Analysis
* **Pretrained Model:** `cardiffnlp/twitter-roberta-base-sentiment-latest`
* **Categories:** `Positive`, `Negative`, `Neutral`
* **Confidence:** Output includes model prediction confidence (0.0 to 1.0).
* **Token Handling:** Messages are truncated to 128 tokens for fast CPU execution.
* **Offline Resilience:** If running in an offline environment without model weights, an integrated rule-based sentiment engine automatically activates, ensuring uninterrupted operation.

### Emotion Detection
* **Pretrained Model:** `bhadresh-psavani/distilbert-base-uncased-emotion` (or `SamLowe/roberta-base-go_emotions`)
* **User-Facing Taxonomy:**
  1. `Joy`
  2. `Sadness`
  3. `Anger`
  4. `Fear`
  5. `Surprise`
  6. `Love`
  7. `Gratitude`
  8. `Neutral`
* **Transparent Mapping:** Documented mappings convert native model labels into the 8 user-facing emotions while preserving confidence scores.

> [!NOTE]
> Sentiment and emotion predictions are automated statistical classifications of linguistic patterns; they are not direct psychoanalytic assessments of an individual's personal intent.

---

## 🔒 Privacy & Security

* **100% Local Execution:** All parsing, statistical computations, and model inferences occur entirely on your local machine.
* **No Cloud Transmission:** Conversations are never sent to external servers or third-party APIs.
* **Session Isolation:** Uploaded chats remain in memory during your active Streamlit session and are discarded upon clearing or closing the tab.

---

## 🧪 Automated Testing

The project includes an automated test suite covering 34 test cases:

```bash
cd project
python -m pytest -v
```

### Test Coverage Breakdown:
* `test_chat_parser.py`: 18 tests covering 12h/24h timestamps, Android & iOS bracketed formats, invisible Unicode markers, multi-line continuations, system phrases, and invalid file detection.
* `test_analytics.py`: 8 tests covering schema enrichment, multi-criteria filtering, descriptive metrics, user activity, 24h & 7-day distributions, and Unicode compound emojis.
* `test_nlp.py`: 5 tests covering sentiment predictions, emotion taxonomy mappings, confidence bounds, and non-text row handling.
* `test_reporting.py`: 3 tests verifying CSV byte formatting and binary PDF structure (`%PDF-` header).

---

## 🌐 Multilingual support

* **Parser:** keeps text in any script, reads dates written with Devanagari, Bengali, Arabic or Persian digits, reads UTF-16 files, and recognises some Spanish, Portuguese, French, German and Hindi media/deleted placeholders. These placeholders were not checked against real exports, and localized AM/PM words are not supported.
* **Language labels:** rough offline estimate from script and common words.
* **Models:** English messages use the English models. All others use `cardiffnlp/twitter-xlm-roberta-base-sentiment` (fine-tuned on Arabic, English, French, German, Hindi, Italian, Spanish and Portuguese) and `MilaNLProc/xlm-emo-t` for emotion. The emotion model is a research release with few classes; results under 0.6 confidence are shown as Neutral. Check its license and data terms before real use.
* **Backup method:** small English, Hindi and Hinglish word lists. Messages it cannot judge in other scripts are left blank.
* **Not yet validated:** neither the real models nor accuracy on Hinglish has been tested here. The PDF report replaces non-Latin characters with `?`, and the word cloud shows Latin words only.

---

## 🧭 Topics and Review

* **Topics:** built-in and custom word lists, topic-wise sentiment over time, a comparison table and automatic suggestions (TF-IDF + NMF, runs locally). Add permanent presets in `modules/topics.py`; topics saved in the app last only for the session.
* **Review (prototype):** word search with surrounding messages, reviewer labels, a SHA-256 of the loaded file and a downloadable session log.

**Limits:** topic matching is literal and cannot tell what a message means. Sentiment is scored per whole message, and the fallback engine relies mainly on English words and emoji. The Review view is **not a forensic tool**: its log is not tamper-proof, it has no user accounts or chain of custody, and its output is not verified evidence. It does not detect crime or score or rank suspects. Analyse a chat only with permission or proper authority.

---

## ⚠️ Known Limitations

1. **Language Scope:** System notification keywords (e.g. `"added"`, `"left"`, `"end-to-end encrypted"`) and media placeholders are currently optimized for English-language WhatsApp exports.
2. **Ambiguous Date Resolution:** Dates where both day and month are $\le 12$ across the entire chat default to standard international `DD/MM/YYYY`.
3. **Display Names with Colons:** If a participant's nickname contains a colon followed by a space (e.g. `"Dr: Smith"`), the message splitter handles the first `: `.
