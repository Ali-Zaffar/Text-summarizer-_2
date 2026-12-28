"""Flask web server. Run: python app.py  ->  http://127.0.0.1:5000"""
import os
from pathlib import Path

from flask import Flask, jsonify, request, send_file
from werkzeug.exceptions import HTTPException

from summarizer import extract_text, summarize

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 15 * 1024 * 1024  # 15 MB
BASE = Path(__file__).parent


@app.after_request
def secure(response):
    response.headers["X-Content-Type-Options"] = "nosniff"
    if not os.environ.get("ALLOW_FRAME"):
        response.headers["X-Frame-Options"] = "DENY"
    response.headers["Referrer-Policy"] = "no-referrer"
    response.headers["Content-Security-Policy"] = (
        "default-src 'self'; style-src 'self' 'unsafe-inline'; "
        "script-src 'self' 'unsafe-inline'; img-src 'self' data:")
    return response


@app.get("/api/health")
def health():
    return jsonify(status="ok")


@app.get("/")
def home():
    return send_file(BASE / "index.html")


@app.post("/api/summarize")
def api_summarize():
    try:
        text = request.form.get("text", "")
        file = request.files.get("file")
        if file and file.filename:
            text = extract_text(file.stream, file.filename)
        result = summarize(text,
                           request.form.get("mode", "extractive"),
                           request.form.get("length", "medium"),
                           request.form.get("style", "paragraph"))
        return jsonify(result)
    except ValueError as e:
        return jsonify(error=str(e)), 400
    except HTTPException:
        raise
    except Exception:
        app.logger.exception("Summarization failed")
        return jsonify(error="Summarization failed. Check the terminal log."), 500


@app.errorhandler(413)
def too_large(_):
    return jsonify(error="File is larger than 15 MB."), 413


if __name__ == "__main__":
    from waitress import serve
    port = int(os.environ.get("PORT", 5000))
    print(f"Open http://127.0.0.1:{port}")
    serve(app, host="127.0.0.1", port=port)
