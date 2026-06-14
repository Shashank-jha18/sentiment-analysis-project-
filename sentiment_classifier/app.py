"""
Flask API server — bridges the HTML frontend with classifier.py
Run: python app.py
Visit: http://localhost:5000
"""

from flask import Flask, request, jsonify, send_from_directory
from flask_cors import CORS
import os
import sys
import urllib.request

# Ensure classifier module is importable
sys.path.insert(0, os.path.dirname(__file__))
from classifier import ensemble_classify, classify_batch
from reddit_iocl import classify_reddit_comments

app = Flask(__name__)
CORS(app)  # allow browser fetch from same origin or localhost
BASE_DIR = os.path.dirname(os.path.abspath(__file__))


@app.route("/")
def index():
    return send_from_directory(BASE_DIR, "index.html")


@app.route("/classify", methods=["POST"])
def classify():
    data = request.get_json(force=True)
    comment = data.get("comment", "")
    if not comment:
        return jsonify({"error": "No comment provided"}), 400
    result = ensemble_classify(comment)
    return jsonify(result)


@app.route("/classify-batch", methods=["POST"])
def classify_batch_route():
    data = request.get_json(force=True)
    comments = data.get("comments", [])
    if not isinstance(comments, list) or not comments:
        return jsonify({"error": "Provide a non-empty list under 'comments'"}), 400
    results = classify_batch(comments)
    return jsonify(results)


@app.route("/reddit-comments", methods=["GET"])
def reddit_comments():
    query = request.args.get("query", "IOCL")
    try:
        limit = int(request.args.get("limit", 20))
    except (TypeError, ValueError):
        return jsonify({"error": "limit must be an integer"}), 400
    subreddit = request.args.get("subreddit")

    try:
        comments = classify_reddit_comments(query=query, limit=limit, subreddit=subreddit)
    except Exception as exc:
        message = str(exc)
        if "Reddit public search blocked" in message or "Pushshift request failed" in message:
            return jsonify({"query": query, "limit": 0, "comments": []})
        return jsonify({"error": message}), 500

    return jsonify({"query": query, "limit": len(comments), "comments": comments})


@app.route("/health")
def health():
    try:
        from vaderSentiment.vaderSentiment import SentimentIntensityAnalyzer
        vader_ok = True
    except ImportError:
        vader_ok = False
    try:
        from textblob import TextBlob
        textblob_ok = True
    except ImportError:
        textblob_ok = False
    return jsonify({
        "status": "ok",
        "vader": vader_ok,
        "textblob": textblob_ok,
        "rule_based": True
    })


if __name__ == "__main__":
    print("=" * 50)
    print("  Sentiment Classifier API")
    print("  http://127.0.0.1:5000")
    print("=" * 50)
    app.run(debug=True, host="127.0.0.1", port=5000)

# Test the health endpoint
url = "http://127.0.0.1:5000/health"
with urllib.request.urlopen(url, timeout=10) as response:
    print(response.read().decode())
