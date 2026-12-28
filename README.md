# Text Summarizer

An Artificial Intelligence course project. It turns long text and documents into short summaries.

## Features
- **Pick key lines**: keeps the most important sentences (TF-IDF, TextRank, MMR).
- **Important points**: the main ideas as short bullet points.
- **Facts and figures**: important sentences that contain numbers, dates and amounts.
- **Write in new words**: new sentences written by a Transformer model (DistilBART).
- Reads text, PDF (also scanned), Word, PowerPoint, Excel, HTML and pictures (OCR).
- Word counts, reduction percentage, keywords, copy and download, dark mode.
- Works offline after the first setup.

## How to run
Use Python 3.10 or 3.11. The first run needs internet.

- Windows: double-click `run.bat`
- Mac or Linux: `./run.sh`

Then open http://127.0.0.1:5000

## Google Colab
Open `Google_Colab/Ali_Project_Colab.ipynb` in Google Colab and run the cells from top to bottom.

## Files
| File | Purpose |
|---|---|
| `app.py` | Web server (Flask) |
| `summarizer.py` | Summarizing methods |
| `reader.py` | Reads files and cleans text |
| `index.html` | User interface |
| `setup_offline.py` | Downloads the model once |
| `requirements.txt` | Libraries |

## Methods
TF-IDF, cosine similarity, TextRank (PageRank), Maximal Marginal Relevance, DistilBART (Transformer encoder-decoder with beam search), OCR.

## Limits
English text only. The scoring weights are chosen by hand, not learned.
