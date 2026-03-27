"""
Endo AI v3 — Feedback System
Stores thumbs up/down ratings with full context (query, mode, papers used).
Used later for fine-tuning dataset construction.
DB table: endo_feedback
"""

import os
import json
import uuid
import psycopg2
import psycopg2.extras
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")


def get_connection():
    return psycopg2.connect(DATABASE_URL)


# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

def setup_feedback_table():
    """Create endo_feedback table. Safe to run multiple times."""
    conn = get_connection()
    cur  = conn.cursor()
    try:
        cur.execute("""
            CREATE TABLE IF NOT EXISTS endo_feedback (
                id           SERIAL PRIMARY KEY,
                feedback_id  TEXT UNIQUE NOT NULL,
                job_id       TEXT NOT NULL,
                user_id      TEXT DEFAULT 'anonymous',
                mode         TEXT NOT NULL,
                query        TEXT NOT NULL,
                rating       SMALLINT NOT NULL CHECK (rating IN (-1, 1)),
                answer_text  TEXT,
                papers_used  JSONB,
                comment      TEXT DEFAULT '',
                created_at   TIMESTAMP DEFAULT NOW()
            );
        """)
        cur.execute("CREATE INDEX IF NOT EXISTS idx_feedback_mode ON endo_feedback (mode);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_feedback_rating ON endo_feedback (rating);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_feedback_user ON endo_feedback (user_id);")
        conn.commit()
        print("Feedback table ready.")
    finally:
        cur.close()
        conn.close()


# ---------------------------------------------------------------------------
# Write feedback
# ---------------------------------------------------------------------------

def save_feedback(
    job_id:      str,
    mode:        str,
    query:       str,
    rating:      int,        # +1 = thumbs up, -1 = thumbs down
    answer_text: str = "",
    papers_used: list = None,
    comment:     str = "",
    user_id:     str = "anonymous",
) -> str:
    """
    Save a feedback record. Returns feedback_id.
    papers_used: list of dicts with pmid, title, year, grade.
    """
    if rating not in (1, -1):
        raise ValueError("rating must be 1 (up) or -1 (down)")

    feedback_id  = str(uuid.uuid4())
    papers_json  = json.dumps(papers_used or [])

    conn = get_connection()
    cur  = conn.cursor()
    try:
        cur.execute("""
            INSERT INTO endo_feedback
                (feedback_id, job_id, user_id, mode, query, rating,
                 answer_text, papers_used, comment)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
        """, (feedback_id, job_id, user_id, mode, query, rating,
              answer_text[:4000], papers_json, comment))
        conn.commit()
        return feedback_id
    finally:
        cur.close()
        conn.close()


# ---------------------------------------------------------------------------
# Read feedback (for future fine-tuning export)
# ---------------------------------------------------------------------------

def get_feedback_stats() -> dict:
    """Summary stats: total, by mode, thumbs up %, recent."""
    conn = get_connection()
    cur  = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
    try:
        cur.execute("SELECT COUNT(*) AS total FROM endo_feedback;")
        total = cur.fetchone()["total"]

        cur.execute("""
            SELECT mode,
                   COUNT(*) AS n,
                   SUM(CASE WHEN rating=1 THEN 1 ELSE 0 END) AS thumbs_up,
                   ROUND(100.0 * SUM(CASE WHEN rating=1 THEN 1 ELSE 0 END) / COUNT(*), 1) AS pct_positive
            FROM endo_feedback
            GROUP BY mode
            ORDER BY mode;
        """)
        by_mode = [dict(r) for r in cur.fetchall()]

        cur.execute("""
            SELECT query, mode, rating, created_at
            FROM endo_feedback
            ORDER BY created_at DESC
            LIMIT 10;
        """)
        recent = [dict(r) for r in cur.fetchall()]
        for r in recent:
            r["created_at"] = r["created_at"].isoformat()

        return {"total": total, "by_mode": by_mode, "recent": recent}
    finally:
        cur.close()
        conn.close()


def export_fine_tuning_dataset(min_examples: int = 10) -> list[dict]:
    """
    Export thumbs-up examples as (query, answer) pairs for fine-tuning.
    Only exports positive examples (rating=1).
    Returns list of {"prompt": ..., "completion": ...} dicts.
    """
    conn = get_connection()
    cur  = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
    try:
        cur.execute("""
            SELECT query, answer_text, mode, papers_used
            FROM endo_feedback
            WHERE rating = 1 AND answer_text != ''
            ORDER BY created_at DESC;
        """)
        rows = cur.fetchall()
        if len(rows) < min_examples:
            return []

        dataset = []
        for r in rows:
            dataset.append({
                "prompt": f"[{r['mode'].upper()}] {r['query']}",
                "completion": r["answer_text"],
                "metadata": {
                    "mode": r["mode"],
                    "papers_used": r["papers_used"],
                }
            })
        return dataset
    finally:
        cur.close()
        conn.close()


def get_low_rated_queries(limit: int = 20) -> list[dict]:
    """
    Return recently downvoted queries — useful for identifying coverage gaps.
    """
    conn = get_connection()
    cur  = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
    try:
        cur.execute("""
            SELECT query, mode, comment, created_at
            FROM endo_feedback
            WHERE rating = -1
            ORDER BY created_at DESC
            LIMIT %s;
        """, (limit,))
        rows = [dict(r) for r in cur.fetchall()]
        for r in rows:
            r["created_at"] = r["created_at"].isoformat()
        return rows
    finally:
        cur.close()
        conn.close()
