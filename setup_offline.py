"""Run ONCE with internet. After this the app works fully offline."""
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from summarizer import MODEL_DIR, MODEL_NAME  # importing also fetches NLTK data

AutoTokenizer.from_pretrained(MODEL_NAME).save_pretrained(MODEL_DIR)
AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME).save_pretrained(MODEL_DIR)
print("Offline setup complete.")
