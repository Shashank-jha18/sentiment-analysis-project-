"""
Fetch Reddit comments for a search query and classify their sentiment.
Uses Pushshift by default, and falls back to Reddit OAuth if Pushshift is blocked.

This module follows Reddit's Responsible Builder Policy:
https://support.reddithelp.com/hc/en-us/articles/42728983564564-Responsible-Builder-Policy
"""

import argparse
from datetime import datetime
from typing import Dict, List, Optional
import os

import requests
from requests.auth import HTTPBasicAuth

from classifier import ensemble_classify

PUSHSHIFT_COMMENT_URLS = [
    "https://api.pushshift.io/reddit/comment/search/",
    "https://api.pushshift.io/reddit/search/comment/",
]
REDDIT_OAUTH_TOKEN_URL = "https://www.reddit.com/api/v1/access_token"
REDDIT_SEARCH_URL = "https://oauth.reddit.com/search"
REDDIT_PUBLIC_SEARCH_URLS = [
    "https://www.reddit.com/search.json",
    "https://old.reddit.com/search.json",
]
DEFAULT_USER_AGENT = "SentimentClassifier/1.0 (by /u/your_username)"


def get_reddit_user_agent() -> str:
    return os.getenv("REDDIT_USER_AGENT", DEFAULT_USER_AGENT)


def has_reddit_oauth_config() -> bool:
    return bool(os.getenv("REDDIT_CLIENT_ID") and os.getenv("REDDIT_CLIENT_SECRET"))


def get_reddit_oauth_token() -> str:
    client_id = os.getenv("REDDIT_CLIENT_ID")
    client_secret = os.getenv("REDDIT_CLIENT_SECRET")
    if not client_id or not client_secret:
        raise RuntimeError(
            "Missing Reddit OAuth credentials. Set REDDIT_CLIENT_ID and REDDIT_CLIENT_SECRET."
        )

    username = os.getenv("REDDIT_USERNAME")
    password = os.getenv("REDDIT_PASSWORD")
    auth = HTTPBasicAuth(client_id, client_secret)
    headers = {"User-Agent": get_reddit_user_agent()}

    if username and password:
        data = {"grant_type": "password", "username": username, "password": password}
    else:
        data = {"grant_type": "client_credentials"}

    response = requests.post(
        REDDIT_OAUTH_TOKEN_URL,
        auth=auth,
        data=data,
        headers=headers,
        timeout=15,
    )
    response.raise_for_status()
    token_data = response.json()
    if "access_token" not in token_data:
        raise RuntimeError(f"Reddit OAuth failed: {token_data}")
    return token_data["access_token"]


def fetch_reddit_comments_pushshift(query: str = "IOCL", limit: int = 25, subreddit: Optional[str] = None) -> List[Dict]:
    if limit <= 0:
        raise ValueError("limit must be a positive integer")

    params = {
        "q": query,
        "size": limit,
        "sort": "desc",
        "sort_type": "created_utc",
    }
    if subreddit:
        params["subreddit"] = subreddit

    headers = {"User-Agent": get_reddit_user_agent()}
    last_error = None
    for url in PUSHSHIFT_COMMENT_URLS:
        try:
            response = requests.get(url, params=params, headers=headers, timeout=15)
            response.raise_for_status()
            payload = response.json()
            return payload.get("data", [])
        except requests.RequestException as exc:
            last_error = exc
            continue

    if last_error:
        raise last_error
    return []


def fetch_reddit_comments_official(query: str = "IOCL", limit: int = 25, subreddit: Optional[str] = None) -> List[Dict]:
    token = get_reddit_oauth_token()
    headers = {
        "Authorization": f"bearer {token}",
        "User-Agent": get_reddit_user_agent(),
    }
    params = {
        "q": query,
        "sort": "new",
        "type": "comment",
        "limit": min(limit, 100),
    }
    if subreddit:
        params["restrict_sr"] = subreddit

    response = requests.get(REDDIT_SEARCH_URL, headers=headers, params=params, timeout=15)
    response.raise_for_status()
    payload = response.json().get("data", {}).get("children", [])
    results: List[Dict] = []

    for item in payload:
        data = item.get("data", {})
        results.append({
            "id": data.get("id"),
            "created_utc": data.get("created_utc"),
            "subreddit": data.get("subreddit"),
            "author": data.get("author"),
            "body": data.get("body", ""),
            "permalink": data.get("permalink", ""),
        })

    return results


def fetch_reddit_comments_public(query: str = "IOCL", limit: int = 25, subreddit: Optional[str] = None) -> List[Dict]:
    headers = {
        "User-Agent": get_reddit_user_agent(),
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
        "Accept-Language": "en-US,en;q=0.9",
        "Referer": "https://www.reddit.com/",
    }
    params = {
        "q": query,
        "sort": "new",
        "type": "comment",
        "limit": min(limit, 100),
    }
    if subreddit:
        params["restrict_sr"] = subreddit

    last_error = None
    for url in REDDIT_PUBLIC_SEARCH_URLS:
        try:
            response = requests.get(url, headers=headers, params=params, timeout=15)
            response.raise_for_status()
            payload = response.json().get("data", {}).get("children", [])
            results: List[Dict] = []

            for item in payload:
                data = item.get("data", {})
                results.append({
                    "id": data.get("id"),
                    "created_utc": data.get("created_utc"),
                    "subreddit": data.get("subreddit"),
                    "author": data.get("author"),
                    "body": data.get("body", ""),
                    "permalink": data.get("permalink", ""),
                })

            return results
        except requests.RequestException as exc:
            last_error = exc
            continue

    raise RuntimeError(f"Reddit public search blocked or unavailable: {last_error}") from last_error


def fetch_reddit_comments(query: str = "IOCL", limit: int = 25, subreddit: Optional[str] = None) -> List[Dict]:
    """Fetch the latest Reddit comments matching a query."""
    if limit <= 0:
        raise ValueError("limit must be a positive integer")

    # First try Pushshift. If Pushshift is unavailable, fall back.
    try:
        return fetch_reddit_comments_pushshift(query=query, limit=limit, subreddit=subreddit)
    except requests.RequestException as exc:
        if has_reddit_oauth_config():
            try:
                return fetch_reddit_comments_official(query=query, limit=limit, subreddit=subreddit)
            except requests.RequestException:
                pass

        try:
            return fetch_reddit_comments_public(query=query, limit=limit, subreddit=subreddit)
        except RuntimeError as e:
            raise RuntimeError("All Reddit data fetch methods failed (Pushshift and Public API are blocked). Please configure Reddit OAuth credentials (REDDIT_CLIENT_ID and REDDIT_CLIENT_SECRET) for the official API fallback.") from e


def classify_reddit_comments(query: str = "IOCL", limit: int = 25, subreddit: Optional[str] = None) -> List[Dict]:
    """Fetch Reddit comments and classify each comment's sentiment."""
    comments = fetch_reddit_comments(query=query, limit=limit, subreddit=subreddit)
    results = []

    for comment in comments:
        body = comment.get("body", "")
        if not body or body.lower() in ["[deleted]", "[removed]"]:
            continue

        classification = ensemble_classify(body)
        results.append({
            "id": comment.get("id"),
            "created_utc": comment.get("created_utc"),
            "created": datetime.utcfromtimestamp(comment.get("created_utc", 0)).isoformat() + "Z",
            "subreddit": comment.get("subreddit"),
            "author": comment.get("author"),
            "body": body,
            "permalink": f"https://reddit.com{comment.get('permalink', '')}",
            "sentiment": classification,
        })

    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch Reddit comments and classify sentiment for IOCL or any other query.")
    parser.add_argument("--query", default="IOCL", help="Search query for Reddit comments")
    parser.add_argument("--limit", type=int, default=25, help="Maximum number of comments to fetch")
    parser.add_argument("--subreddit", default=None, help="Optional subreddit filter")
    args = parser.parse_args()

    comments = classify_reddit_comments(query=args.query, limit=args.limit, subreddit=args.subreddit)
    for item in comments:
        score = item["sentiment"]["score"]
        label = item["sentiment"]["label"]
        sentiment = item["sentiment"]["sentiment"]
        print(f"[{sentiment} {score:+.4f}] /r/{item['subreddit']} - {item['body']}")
        print(f"https://reddit.com{item['permalink']}\n")


if __name__ == "__main__":
    main()
