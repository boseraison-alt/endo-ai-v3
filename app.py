"""
Endo AI v3 — Flask Web Server
New in v3:
  - POST /feedback — thumbs up/down with context
  - GET  /cme-record — user's full CME log + total credits
  - GET  /download-certificate — Word doc certificate
  - Automatic CME log on every completed job
"""

import os
import io
import json
import uuid
import threading
import time
from datetime import datetime
from flask import Flask, request, jsonify, render_template, send_file
from dotenv import load_dotenv
import openai
from docx import Document
from docx.shared import Pt
from docx.enum.text import WD_ALIGN_PARAGRAPH

from endo_ai import (
    classify_intent as detect_intent,
    build_evidence_base,
    build_expanded_evidence_base,
    answer_clinical_question,
    run_literature_search,
    generate_deep_learning_content,
    estimate_job_cost,
    DURATION_CONFIG,
)
from feedback import setup_feedback_table, save_feedback, get_feedback_stats, get_low_rated_queries
from cme      import setup_cme_table, log_completion, get_user_records, generate_certificate

try:
    from library import search_library
    LIBRARY_AVAILABLE = True
except Exception:
    LIBRARY_AVAILABLE = False
    search_library = None

load_dotenv()

app = Flask(__name__)
openai_client = openai.OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

# ---------------------------------------------------------------------------
# DB setup on first run
# ---------------------------------------------------------------------------

_db_ready = False
def ensure_db():
    global _db_ready
    if not _db_ready:
        try:
            setup_feedback_table()
            setup_cme_table()
            _db_ready = True
        except Exception as e:
            print(f"DB setup warning: {e}")

# ---------------------------------------------------------------------------
# In-memory job store
# ---------------------------------------------------------------------------

jobs      = {}
jobs_lock = threading.Lock()


def create_job(mode: str, query: str, params: dict) -> str:
    job_id = str(uuid.uuid4())
    with jobs_lock:
        jobs[job_id] = {
            "id": job_id, "mode": mode, "query": query, "params": params,
            "status": "queued", "progress": 0, "message": "Queued...",
            "result": None, "error": None,
            "abort_event": threading.Event(),
            "created_at": datetime.now().isoformat(),
        }
    return job_id


def update_job(job_id: str, **kwargs):
    with jobs_lock:
        if job_id in jobs:
            jobs[job_id].update(kwargs)


def get_job(job_id: str) -> dict | None:
    with jobs_lock:
        j = jobs.get(job_id)
        if j:
            copy = {k: v for k, v in j.items() if k != "abort_event"}
            if isinstance(copy.get("result"), dict):
                copy["result"] = {
                    k: v for k, v in copy["result"].items()
                    if not isinstance(v, (bytes, bytearray))
                }
            return copy
    return None


# ---------------------------------------------------------------------------
# Voice definitions
# ---------------------------------------------------------------------------

VOICES = [
    {"id": "onyx",    "name": "Onyx",    "description": "Deep and authoritative — senior clinician at a conference"},
    {"id": "echo",    "name": "Echo",    "description": "Clear and professional — clean lecture delivery"},
    {"id": "fable",   "name": "Fable",   "description": "Warm and expressive — engaging teaching style"},
    {"id": "nova",    "name": "Nova",    "description": "Friendly and conversational — great for residents"},
    {"id": "shimmer", "name": "Shimmer", "description": "Measured and precise — methodical clinical emphasis"},
    {"id": "alloy",   "name": "Alloy",   "description": "Neutral and balanced — versatile for any content"},
]

# ---------------------------------------------------------------------------
# Routes — UI
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    ensure_db()
    return render_template("index.html")

@app.route("/voices")
def get_voices():
    return jsonify(VOICES)

# ---------------------------------------------------------------------------
# Routes — Job management
# ---------------------------------------------------------------------------

@app.route("/estimate-cost", methods=["POST"])
def estimate_cost():
    data     = request.json or {}
    est      = estimate_job_cost(
        data.get("mode", "qa"), data.get("query", ""),
        int(data.get("duration_minutes", 20)), int(data.get("top_n", 20))
    )
    return jsonify(est)


@app.route("/start-job", methods=["POST"])
def start_job():
    data  = request.json or {}
    query = data.get("query", "").strip()
    if not query:
        return jsonify({"error": "Query required"}), 400

    mode  = data.get("mode") or detect_intent(query)
    params = {
        "duration_minutes":   int(data.get("duration_minutes", 20)),
        "top_n":              int(data.get("top_n", 20)),
        "voice":              data.get("voice", "onyx"),
        "include_word_report": data.get("include_word_report", False),
        "tts_enabled":        data.get("tts_enabled", False),
        "user_id":            data.get("user_id", "anonymous"),
        "user_name":          data.get("user_name", ""),
    }

    job_id = create_job(mode, query, params)
    threading.Thread(target=run_job_worker, args=(job_id,), daemon=True).start()
    return jsonify({"job_id": job_id, "mode": mode})


@app.route("/job-status/<job_id>")
def job_status(job_id: str):
    job = get_job(job_id)
    if not job:
        return jsonify({"error": "Job not found"}), 404
    return jsonify(job)


@app.route("/abort/<job_id>", methods=["POST"])
def abort_job(job_id: str):
    with jobs_lock:
        job = jobs.get(job_id)
        if not job:
            return jsonify({"error": "Job not found"}), 404
        job["abort_event"].set()
        job["status"]  = "aborted"
        job["message"] = "Aborted by user."
    return jsonify({"status": "aborted"})


@app.route("/download-report/<job_id>")
def download_report(job_id: str):
    job = get_job(job_id)
    if not job or job.get("status") != "complete":
        return jsonify({"error": "Report not ready"}), 404
    content = job.get("result", {}).get("word_report_content")
    if not content:
        return jsonify({"error": "No report generated"}), 404
    doc_bytes = build_word_document(content)
    return send_file(
        io.BytesIO(doc_bytes),
        mimetype="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        as_attachment=True,
        download_name=f"EndoAI_{job_id[:8]}.docx",
    )


@app.route("/download-audio/<job_id>")
def download_audio(job_id: str):
    job = get_job(job_id)
    if not job or job.get("status") != "complete":
        return jsonify({"error": "Audio not ready"}), 404
    audio_data = job.get("result", {}).get("audio_bytes")
    if not audio_data:
        return jsonify({"error": "No audio generated"}), 404
    return send_file(
        io.BytesIO(audio_data), mimetype="audio/mpeg",
        as_attachment=True, download_name=f"EndoAI_{job_id[:8]}.mp3",
    )

# ---------------------------------------------------------------------------
# Routes — Feedback (v3 NEW)
# ---------------------------------------------------------------------------

@app.route("/feedback", methods=["POST"])
def submit_feedback():
    """
    POST { job_id, rating (1/-1), comment="" }
    Looks up job context automatically.
    """
    data    = request.json or {}
    job_id  = data.get("job_id", "")
    rating  = data.get("rating")
    comment = data.get("comment", "")

    if rating not in (1, -1):
        return jsonify({"error": "rating must be 1 or -1"}), 400

    job = get_job(job_id)
    if not job:
        return jsonify({"error": "Job not found"}), 404

    result  = job.get("result", {})
    papers  = result.get("papers", result.get("top_papers", []))
    papers_summary = [
        {"pmid": p.get("pmid"), "title": p.get("title"), "year": p.get("year"),
         "grade": p.get("evidence", {}).get("grade", "?")}
        for p in (papers or [])[:15]
    ]

    try:
        feedback_id = save_feedback(
            job_id      = job_id,
            mode        = job.get("mode", "qa"),
            query       = job.get("query", ""),
            rating      = rating,
            answer_text = result.get("answer", ""),
            papers_used = papers_summary,
            comment     = comment,
            user_id     = job.get("params", {}).get("user_id", "anonymous"),
        )
        return jsonify({"feedback_id": feedback_id, "saved": True})
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/feedback-stats")
def feedback_stats():
    """Admin route: overall feedback stats."""
    try:
        return jsonify(get_feedback_stats())
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/feedback-gaps")
def feedback_gaps():
    """Admin route: recent downvoted queries (coverage gaps)."""
    try:
        return jsonify(get_low_rated_queries())
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ---------------------------------------------------------------------------
# Routes — CME (v3 NEW)
# ---------------------------------------------------------------------------

@app.route("/cme-record")
def cme_record():
    """GET /cme-record?user_id=xxx — full CME log + total credits."""
    user_id = request.args.get("user_id", "anonymous")
    try:
        return jsonify(get_user_records(user_id))
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/download-certificate")
def download_certificate():
    """GET /download-certificate?user_id=xxx — Word doc certificate."""
    user_id = request.args.get("user_id", "anonymous")
    try:
        cert_bytes = generate_certificate(user_id)
        return send_file(
            io.BytesIO(cert_bytes),
            mimetype="application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            as_attachment=True,
            download_name=f"EndoAI_Certificate_{user_id[:12]}.docx",
        )
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ---------------------------------------------------------------------------
# Job worker (v3: auto-logs CME on completion)
# ---------------------------------------------------------------------------

def run_job_worker(job_id: str):
    with jobs_lock:
        job = jobs.get(job_id)
        if not job: return
        abort_event = job["abort_event"]
        query       = job["query"]
        mode        = job["mode"]
        params      = job["params"]

    def progress(msg, pct):
        update_job(job_id, message=msg, progress=pct, status="running")

    try:
        update_job(job_id, status="running", message="Starting...", progress=1)
        db_fn = search_library if LIBRARY_AVAILABLE else None

        if mode == "qa":
            papers = build_evidence_base(
                query, max_papers=15, abort_event=abort_event,
                progress_callback=progress, db_search_fn=db_fn)
            if abort_event.is_set(): return
            result = answer_clinical_question(query, papers, abort_event, progress)

        elif mode == "literature_search":
            papers = run_literature_search(
                query, top_n=params.get("top_n", 20), abort_event=abort_event,
                progress_callback=progress, db_search_fn=db_fn)
            result = {"papers": papers}

        elif mode == "deep_learning":
            duration       = params.get("duration_minutes", 20)
            include_report = params.get("include_word_report", False)
            papers = build_expanded_evidence_base(
                query, duration_minutes=duration, abort_event=abort_event,
                progress_callback=progress, db_search_fn=db_fn)
            if abort_event.is_set(): return
            result = generate_deep_learning_content(
                topic=query, duration_minutes=duration, papers=papers,
                include_word_report=include_report,
                abort_event=abort_event, progress_callback=progress)
            if params.get("tts_enabled") and not abort_event.is_set():
                narration = result.get("narration", "")
                if narration:
                    progress("Generating audio narration...", 96)
                    result["audio_bytes"] = generate_tts(narration, params.get("voice", "onyx"))
                    result["has_audio"] = True
        else:
            result = {"error": f"Unknown mode: {mode}"}

        if abort_event.is_set():
            update_job(job_id, status="aborted", message="Aborted.", progress=100)
        else:
            update_job(job_id, status="complete", message="Done!", progress=100, result=result)

            # v3: auto-log CME completion
            try:
                cme = log_completion(
                    job_id           = job_id,
                    mode             = mode,
                    topic            = query[:200],
                    duration_minutes = params.get("duration_minutes", 0) if mode == "deep_learning" else 0,
                    user_id          = params.get("user_id", "anonymous"),
                    user_name        = params.get("user_name", ""),
                )
                update_job(job_id, cme_record=cme)
            except Exception:
                pass  # CME logging failure should never break the job

    except Exception as e:
        update_job(job_id, status="error", message=str(e), progress=100, error=str(e))


# ---------------------------------------------------------------------------
# TTS
# ---------------------------------------------------------------------------

def generate_tts(text: str, voice: str = "onyx") -> bytes:
    max_chunk = 4000
    words, chunks, current, current_len = text.split(), [], [], 0
    for word in words:
        current_len += len(word) + 1
        current.append(word)
        if current_len >= max_chunk:
            chunks.append(" ".join(current))
            current, current_len = [], 0
    if current:
        chunks.append(" ".join(current))
    parts = []
    for chunk in chunks:
        resp = openai_client.audio.speech.create(model="tts-1-hd", voice=voice, input=chunk)
        parts.append(resp.content)
    return b"".join(parts)


# ---------------------------------------------------------------------------
# Word document builder
# ---------------------------------------------------------------------------

def build_word_document(content: dict) -> bytes:
    doc = Document()
    tp  = doc.add_heading(content.get("title", "Endo AI Report"), level=0)
    tp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    dp = doc.add_paragraph(content.get("date", datetime.now().strftime("%B %d, %Y")))
    dp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    dp.runs[0].italic = True
    doc.add_paragraph()

    objs = content.get("objectives", [])
    if objs:
        doc.add_heading("Learning Objectives", level=1)
        for o in objs:
            doc.add_paragraph(o, style="List Bullet")

    doc.add_paragraph()
    secs = content.get("sections", [])
    if secs:
        doc.add_heading("Presentation Content", level=1)
        for sec in secs:
            if sec.get("heading"):
                doc.add_heading(sec["heading"], level=2)
            for b in sec.get("bullets", []):
                doc.add_paragraph(b, style="List Bullet")
            if sec.get("narration"):
                p = doc.add_paragraph(sec["narration"])
                p.runs[0].italic = True
                p.runs[0].font.size = Pt(10)

    doc.add_page_break()
    refs = content.get("references", [])
    if refs:
        doc.add_heading("Evidence Base", level=1)
        tbl  = doc.add_table(rows=1, cols=6)
        tbl.style = "Table Grid"
        for i, h in enumerate(["#", "Title", "Year", "Journal", "Grade", "Flags"]):
            tbl.rows[0].cells[i].text = h
            tbl.rows[0].cells[i].paragraphs[0].runs[0].bold = True
        for ref in refs:
            row = tbl.add_row().cells
            row[0].text = str(ref.get("rank", ""))
            row[1].text = ref.get("title", "")[:70]
            row[2].text = str(ref.get("year", ""))
            row[3].text = ref.get("journal", "")
            row[4].text = ref.get("grade", "")
            flags = []
            if ref.get("is_old"):   flags.append("OLD")
            if ref.get("has_coi"):  flags.append("COI")
            row[5].text = ", ".join(flags)

    doc.add_paragraph()
    fp = doc.add_paragraph("Generated by Endo AI v3 — For educational purposes only.")
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    fp.runs[0].italic = True
    fp.runs[0].font.size = Pt(9)

    buf = io.BytesIO()
    doc.save(buf)
    buf.seek(0)
    return buf.read()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    print(f"Endo AI v3 starting on port {port}")
    app.run(debug=False, host="0.0.0.0", port=port)
