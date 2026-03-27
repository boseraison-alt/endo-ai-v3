"""
Endo AI v3 — CME / CPD Learning Record System
Tracks verified completion of each session and calculates credit hours.
DB table: endo_cme_records
Certificate download: Word doc with session log.

Credit allocation:
  Q&A answer         → 0.25 AMA PRA Category 1 Credit (15-min activity)
  Literature search  → 0.25 credit
  Deep learning 5min → 0.08 credit
  Deep learning 10   → 0.17
  Deep learning 20   → 0.33
  Deep learning 30   → 0.5
  Deep learning 45   → 0.75
  Deep learning 60   → 1.0
"""

import os
import io
import uuid
import psycopg2
import psycopg2.extras
from datetime import datetime
from dotenv import load_dotenv
from docx import Document
from docx.shared import Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")

# Credit map
CME_CREDITS = {
    "qa": 0.25,
    "literature_search": 0.25,
    "deep_learning_5":  0.08,
    "deep_learning_10": 0.17,
    "deep_learning_15": 0.25,
    "deep_learning_20": 0.33,
    "deep_learning_30": 0.50,
    "deep_learning_45": 0.75,
    "deep_learning_60": 1.00,
}


def credits_for_session(mode: str, duration_minutes: int = 0) -> float:
    if mode == "deep_learning":
        key = f"deep_learning_{duration_minutes}"
        # Round to nearest defined bracket
        brackets = [5, 10, 15, 20, 30, 45, 60]
        closest = min(brackets, key=lambda b: abs(b - duration_minutes))
        return CME_CREDITS.get(f"deep_learning_{closest}", 0.33)
    return CME_CREDITS.get(mode, 0.0)


def get_connection():
    return psycopg2.connect(DATABASE_URL)


# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

def setup_cme_table():
    """Create endo_cme_records table. Safe to run multiple times."""
    conn = get_connection()
    cur  = conn.cursor()
    try:
        cur.execute("""
            CREATE TABLE IF NOT EXISTS endo_cme_records (
                id              SERIAL PRIMARY KEY,
                record_id       TEXT UNIQUE NOT NULL,
                user_id         TEXT NOT NULL DEFAULT 'anonymous',
                user_name       TEXT DEFAULT '',
                job_id          TEXT NOT NULL,
                mode            TEXT NOT NULL,
                topic           TEXT NOT NULL,
                duration_minutes INTEGER DEFAULT 0,
                credits         NUMERIC(4,2) NOT NULL,
                certificate_no  TEXT UNIQUE NOT NULL,
                completed_at    TIMESTAMP DEFAULT NOW(),
                program_name    TEXT DEFAULT 'Endo AI'
            );
        """)
        cur.execute("CREATE INDEX IF NOT EXISTS idx_cme_user ON endo_cme_records (user_id);")
        cur.execute("CREATE INDEX IF NOT EXISTS idx_cme_date ON endo_cme_records (completed_at);")
        conn.commit()
        print("CME table ready.")
    finally:
        cur.close()
        conn.close()


# ---------------------------------------------------------------------------
# Log a completed session
# ---------------------------------------------------------------------------

def log_completion(
    job_id:           str,
    mode:             str,
    topic:            str,
    duration_minutes: int  = 0,
    user_id:          str  = "anonymous",
    user_name:        str  = "",
    program_name:     str  = "Endo AI",
) -> dict:
    """
    Log a completed learning session and return the CME record.
    Returns dict with record_id, credits, certificate_no.
    """
    credits        = credits_for_session(mode, duration_minutes)
    record_id      = str(uuid.uuid4())
    certificate_no = f"ENDOAI-{datetime.now().strftime('%Y%m%d')}-{record_id[:8].upper()}"

    conn = get_connection()
    cur  = conn.cursor()
    try:
        cur.execute("""
            INSERT INTO endo_cme_records
                (record_id, user_id, user_name, job_id, mode, topic,
                 duration_minutes, credits, certificate_no, program_name)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
        """, (record_id, user_id, user_name, job_id, mode, topic,
              duration_minutes, credits, certificate_no, program_name))
        conn.commit()
        return {
            "record_id":      record_id,
            "credits":        float(credits),
            "certificate_no": certificate_no,
            "completed_at":   datetime.now().isoformat(),
        }
    finally:
        cur.close()
        conn.close()


# ---------------------------------------------------------------------------
# Fetch records
# ---------------------------------------------------------------------------

def get_user_records(user_id: str = "anonymous") -> dict:
    """
    Return all CME records for a user plus total credits.
    """
    conn = get_connection()
    cur  = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
    try:
        cur.execute("""
            SELECT record_id, mode, topic, duration_minutes, credits,
                   certificate_no, completed_at, program_name
            FROM endo_cme_records
            WHERE user_id = %s
            ORDER BY completed_at DESC;
        """, (user_id,))
        rows = [dict(r) for r in cur.fetchall()]
        for r in rows:
            r["completed_at"] = r["completed_at"].isoformat()
            r["credits"]      = float(r["credits"])

        total = sum(r["credits"] for r in rows)
        by_mode = {}
        for r in rows:
            by_mode[r["mode"]] = round(by_mode.get(r["mode"], 0) + r["credits"], 2)

        return {"records": rows, "total_credits": round(total, 2), "by_mode": by_mode}
    finally:
        cur.close()
        conn.close()


def get_all_records_admin() -> list[dict]:
    """Admin view: all records across all users."""
    conn = get_connection()
    cur  = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
    try:
        cur.execute("""
            SELECT user_id, user_name, mode, topic, credits, certificate_no, completed_at
            FROM endo_cme_records
            ORDER BY completed_at DESC
            LIMIT 500;
        """)
        rows = [dict(r) for r in cur.fetchall()]
        for r in rows:
            r["completed_at"] = r["completed_at"].isoformat()
            r["credits"]      = float(r["credits"])
        return rows
    finally:
        cur.close()
        conn.close()


# ---------------------------------------------------------------------------
# Certificate Word document
# ---------------------------------------------------------------------------

def generate_certificate(user_id: str = "anonymous") -> bytes:
    """
    Generate a Word document certificate listing all sessions and total credits.
    Returns .docx bytes.
    """
    data      = get_user_records(user_id)
    records   = data["records"]
    total     = data["total_credits"]
    user_name = records[0].get("user_name", "") if records else ""
    display   = user_name if user_name else user_id

    doc = Document()

    # Header
    title_p = doc.add_heading("Certificate of Completion", level=0)
    title_p.alignment = WD_ALIGN_PARAGRAPH.CENTER

    prog_p = doc.add_paragraph("Endo AI — Evidence-Based Endodontic Education")
    prog_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    prog_p.runs[0].italic = True

    doc.add_paragraph()

    # Recipient
    doc.add_heading("Awarded to", level=2)
    name_p = doc.add_paragraph(display)
    name_p.runs[0].font.size = Pt(16)
    name_p.runs[0].bold = True
    name_p.alignment = WD_ALIGN_PARAGRAPH.CENTER

    doc.add_paragraph()

    # Summary box
    doc.add_heading("Credit Summary", level=2)
    summary_table = doc.add_table(rows=3, cols=2)
    summary_table.style = "Table Grid"
    cells = summary_table.rows
    cells[0].cells[0].text = "Total Credits Earned"
    cells[0].cells[1].text = f"{total:.2f} AMA PRA Category 1 Credit(s)™"
    cells[1].cells[0].text = "Program"
    cells[1].cells[1].text = "Endo AI — Evidence-Based Endodontic Education"
    cells[2].cells[0].text = "Date Issued"
    cells[2].cells[1].text = datetime.now().strftime("%B %d, %Y")

    doc.add_paragraph()
    doc.add_page_break()

    # Session log
    doc.add_heading("Learning Activity Log", level=1)

    if records:
        tbl = doc.add_table(rows=1, cols=5)
        tbl.style = "Table Grid"
        hdrs = tbl.rows[0].cells
        for i, h in enumerate(["Date", "Topic", "Activity Type", "Duration", "Credits"]):
            hdrs[i].text = h
            hdrs[i].paragraphs[0].runs[0].bold = True

        for r in records:
            row = tbl.add_row().cells
            row[0].text = r["completed_at"][:10]
            row[1].text = r["topic"][:60]
            row[2].text = r["mode"].replace("_", " ").title()
            row[3].text = f"{r['duration_minutes']} min" if r["duration_minutes"] else "—"
            row[4].text = f"{r['credits']:.2f}"
    else:
        doc.add_paragraph("No sessions recorded yet.")

    doc.add_paragraph()

    # Disclaimer
    disc_p = doc.add_paragraph(
        "This certificate is issued by Endo AI for educational purposes. "
        "Endo AI is not an accredited CME provider. Verify credit acceptance "
        "with your state dental board or certifying organization before submission."
    )
    disc_p.runs[0].font.size = Pt(9)
    disc_p.runs[0].italic    = True
    disc_p.alignment = WD_ALIGN_PARAGRAPH.CENTER

    buf = io.BytesIO()
    doc.save(buf)
    buf.seek(0)
    return buf.read()
