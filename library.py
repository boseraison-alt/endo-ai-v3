"""
Endo AI v2 — Local Vector Library
MedCPT Article Encoder embeddings stored in Neon Postgres with pgvector.
"""

import os
import sys
import json
import time
import psycopg2
import psycopg2.extras
from dotenv import load_dotenv
from endo_ai import (
    search_pubmed,
    fetch_pubmed_details,
    embed_query,
    embed_article,
    check_retraction,
    calculate_evidence_score,
)

load_dotenv()

DATABASE_URL = os.getenv("DATABASE_URL")

# ---------------------------------------------------------------------------
# Core endodontic topics for library build
# ---------------------------------------------------------------------------

CORE_TOPICS = [
    "pulp capping mineral trioxide aggregate",
    "vital pulp therapy outcomes",
    "endodontic treatment success rates",
    "root canal retreatment prognosis",
    "periapical healing after root canal",
    "nickel titanium rotary instrumentation",
    "sodium hypochlorite irrigation endodontics",
    "calcium silicate cement endodontics",
    "bioceramic sealer root canal",
    "warm vertical compaction gutta percha",
    "cone beam CT endodontic diagnosis",
    "external cervical resorption treatment",
    "internal root resorption management",
    "cracked tooth diagnosis treatment",
    "endodontic microsurgery apicoectomy",
    "regenerative endodontic procedures",
    "traumatic dental injuries pulp",
    "single visit vs multiple visit root canal",
    "post and core endodontics",
    "dental pain pulpitis diagnosis",
    "apexification apexogenesis",
    "endodontic flare up prevention",
    "root canal irrigant activation",
    "Guided endodontics CBCT stent",
    "endodontic outcome implant comparison",
]


# ---------------------------------------------------------------------------
# Database setup
# ---------------------------------------------------------------------------

def get_connection():
    return psycopg2.connect(DATABASE_URL)


def setup_library():
    """Create the endo_papers_v2 table with pgvector support."""
    conn = get_connection()
    cur = conn.cursor()
    try:
        cur.execute("CREATE EXTENSION IF NOT EXISTS vector;")
        cur.execute("""
            CREATE TABLE IF NOT EXISTS endo_papers_v2 (
                id SERIAL PRIMARY KEY,
                pmid TEXT UNIQUE NOT NULL,
                title TEXT,
                abstract TEXT,
                year INTEGER,
                journal TEXT,
                pub_types JSONB,
                citations INTEGER DEFAULT 0,
                follow_up_months INTEGER DEFAULT 0,
                evidence_score INTEGER DEFAULT 0,
                evidence_grade TEXT DEFAULT 'E',
                has_coi BOOLEAN DEFAULT FALSE,
                coi_note TEXT DEFAULT '',
                embedding vector(768),
                added_at TIMESTAMP DEFAULT NOW()
            );
        """)
        cur.execute("""
            CREATE INDEX IF NOT EXISTS endo_papers_v2_embedding_idx
            ON endo_papers_v2
            USING ivfflat (embedding vector_cosine_ops)
            WITH (lists = 100);
        """)
        conn.commit()
        print("Library table created successfully.")
    finally:
        cur.close()
        conn.close()


# ---------------------------------------------------------------------------
# Add / update papers
# ---------------------------------------------------------------------------

def upsert_paper(paper: dict, embedding: list[float]):
    """Insert or update a paper in the library."""
    ev = paper.get("evidence", {})
    conn = get_connection()
    cur = conn.cursor()
    try:
        cur.execute("""
            INSERT INTO endo_papers_v2
                (pmid, title, abstract, year, journal, pub_types,
                 citations, follow_up_months, evidence_score, evidence_grade,
                 has_coi, coi_note, embedding)
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (pmid) DO UPDATE SET
                title = EXCLUDED.title,
                abstract = EXCLUDED.abstract,
                year = EXCLUDED.year,
                citations = EXCLUDED.citations,
                evidence_score = EXCLUDED.evidence_score,
                evidence_grade = EXCLUDED.evidence_grade,
                has_coi = EXCLUDED.has_coi,
                coi_note = EXCLUDED.coi_note,
                embedding = EXCLUDED.embedding;
        """, (
            paper["pmid"],
            paper.get("title", ""),
            paper.get("abstract", ""),
            paper.get("year", 2000),
            paper.get("journal", ""),
            json.dumps(paper.get("pub_types", [])),
            paper.get("citations", 0),
            paper.get("follow_up_months", 0),
            ev.get("score", 0),
            ev.get("grade", "E"),
            paper.get("has_coi", False),
            paper.get("coi_note", ""),
            embedding,
        ))
        conn.commit()
    finally:
        cur.close()
        conn.close()


# ---------------------------------------------------------------------------
# Search library
# ---------------------------------------------------------------------------

def search_library(query: str, limit: int = 20) -> list[dict]:
    """
    Semantic search using MedCPT Query Encoder against stored article embeddings.
    Returns list of paper dicts.
    """
    try:
        query_vec = embed_query(query)
    except Exception as e:
        print(f"Query embedding failed: {e}")
        return []

    conn = get_connection()
    cur = conn.cursor(cursor_factory=psycopg2.extras.RealDictCursor)
    try:
        # pgvector cosine similarity search
        cur.execute("""
            SELECT
                pmid, title, abstract, year, journal,
                pub_types, citations, follow_up_months,
                evidence_score, evidence_grade, has_coi, coi_note,
                1 - (embedding <=> %s::vector) AS similarity
            FROM endo_papers_v2
            ORDER BY embedding <=> %s::vector
            LIMIT %s;
        """, (query_vec, query_vec, limit))
        rows = cur.fetchall()

        papers = []
        for row in rows:
            p = dict(row)
            p["pub_types"] = p.get("pub_types") or []
            p["evidence"] = {
                "score": p.pop("evidence_score", 0),
                "grade": p.pop("evidence_grade", "E"),
            }
            papers.append(p)
        return papers
    except Exception as e:
        print(f"Library search error: {e}")
        return []
    finally:
        cur.close()
        conn.close()


# ---------------------------------------------------------------------------
# Library build
# ---------------------------------------------------------------------------

def build_library(topics: list[str] = None, papers_per_topic: int = 15):
    """
    Fetch papers for all core topics, embed with MedCPT, store in Neon.
    This is a one-time setup — takes 30-45 minutes.
    """
    if topics is None:
        topics = CORE_TOPICS

    total = len(topics)
    print(f"\nBuilding library — {total} topics, ~{papers_per_topic} papers each")
    print("This will take approximately 30-45 minutes.\n")

    papers_added = 0
    papers_skipped = 0

    for topic_idx, topic in enumerate(topics):
        print(f"[{topic_idx + 1}/{total}] {topic}")

        pmids = search_pubmed(topic, max_results=papers_per_topic + 5)
        if not pmids:
            print(f"  No results for: {topic}")
            continue

        papers = fetch_pubmed_details(pmids)
        print(f"  Fetched {len(papers)} papers")

        for paper in papers:
            # Skip retracted
            if check_retraction(paper["pmid"], paper.get("pub_types", [])):
                papers_skipped += 1
                continue

            # Skip if no abstract
            if not paper.get("abstract"):
                papers_skipped += 1
                continue

            # Score paper
            paper["evidence"] = calculate_evidence_score(paper)

            # Embed
            try:
                embedding = embed_article(paper["title"], paper["abstract"])
                if not embedding:
                    continue
            except Exception as e:
                print(f"  Embedding failed for {paper['pmid']}: {e}")
                continue

            # Store
            try:
                upsert_paper(paper, embedding)
                papers_added += 1
            except Exception as e:
                print(f"  DB error for {paper['pmid']}: {e}")
                continue

            time.sleep(0.1)  # Rate limit

        print(f"  Added {papers_added} total so far")
        time.sleep(1)

    print(f"\nLibrary build complete.")
    print(f"Papers added/updated: {papers_added}")
    print(f"Papers skipped: {papers_skipped}")


def update_library():
    """Nightly update — fetch recent papers for all topics."""
    print("Running nightly library update...")
    build_library(papers_per_topic=5)


def library_stats():
    """Print library statistics."""
    conn = get_connection()
    cur = conn.cursor()
    try:
        cur.execute("SELECT COUNT(*) FROM endo_papers_v2;")
        total = cur.fetchone()[0]

        cur.execute("SELECT evidence_grade, COUNT(*) FROM endo_papers_v2 GROUP BY evidence_grade ORDER BY evidence_grade;")
        by_grade = dict(cur.fetchall())

        cur.execute("SELECT MIN(year), MAX(year), AVG(year)::int FROM endo_papers_v2;")
        min_yr, max_yr, avg_yr = cur.fetchone()

        cur.execute("SELECT COUNT(*) FROM endo_papers_v2 WHERE has_coi = TRUE;")
        coi_count = cur.fetchone()[0]

        print(f"\n=== Endo AI v2 Library Stats ===")
        print(f"Total papers:    {total}")
        print(f"Grade breakdown: {by_grade}")
        print(f"Year range:      {min_yr}–{max_yr} (avg {avg_yr})")
        print(f"COI flagged:     {coi_count}")
    finally:
        cur.close()
        conn.close()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "help"

    if cmd == "setup":
        setup_library()
    elif cmd == "build":
        setup_library()
        build_library()
    elif cmd == "update":
        update_library()
    elif cmd == "stats":
        library_stats()
    elif cmd == "search":
        query = " ".join(sys.argv[2:]) if len(sys.argv) > 2 else "root canal treatment outcomes"
        results = search_library(query, limit=5)
        for r in results:
            print(f"\n[{r.get('evidence',{}).get('grade','?')}] {r['title']} ({r['year']})")
            print(f"    {r.get('abstract','')[:150]}...")
    else:
        print("Usage: py library.py [setup|build|update|stats|search <query>]")
