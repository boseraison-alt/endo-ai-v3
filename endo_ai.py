"""
Endo AI v3 — Core Engine
New in v3:
  - COI blocklist (known dental industry funders)
  - Currency filter (flags papers >8yr in Q&A, prefers recent)
  - Claude-based intent classifier (replaces regex)
  - Embed cache (disk-backed, up to 500 entries)
"""

import os
import re
import json
import time
import hashlib
import threading
import requests
import anthropic
from datetime import datetime
from typing import Optional
from dotenv import load_dotenv

load_dotenv()

ANTHROPIC_API_KEY = os.getenv("ANTHROPIC_API_KEY")
HF_API_TOKEN      = os.getenv("HF_API_TOKEN")
PUBMED_API_KEY    = os.getenv("PUBMED_API_KEY", "")

client = anthropic.Anthropic(api_key=ANTHROPIC_API_KEY)

# ---------------------------------------------------------------------------
# COI Blocklist — known dental industry funders (v3 NEW)
# ---------------------------------------------------------------------------

COI_FUNDER_BLOCKLIST = [
    "dentsply", "sirona", "dentsply sirona",
    "kerr", "kerr corporation", "kerr dental",
    "coltene", "coltène", "coltene whaledent",
    "brasseler", "brasseler usa",
    "ultradent",
    "3m espe", "3m oral care",
    "ivoclar", "ivoclar vivadent",
    "voco",
    "septodont",
    "fkg dentaire", "fkg",
    "vdw gmbh", "vdw dental",
    "micro-mega", "micromega",
    "mani inc", "mani dental",
    "komet dental",
    "maillefer", "dentsply maillefer",
    "ormco",
    "envista",
    "solventum",          # formerly 3M dental spinoff
    "gc corporation", "gc america",
    "shofu",
    "danaher",
    "henry schein",       # distribution but occasionally funds studies
    "patterson dental",
]


def check_coi_blocklist(abstract: str, title: str) -> tuple[bool, str]:
    """
    Fast blocklist check against known dental industry funders.
    Returns (has_coi, funder_name_found).
    Checks abstract + title text case-insensitively.
    """
    text = (abstract + " " + title).lower()
    for funder in COI_FUNDER_BLOCKLIST:
        if funder in text:
            return True, funder.title()
    return False, ""


def detect_coi(abstract: str, title: str) -> tuple[bool, str]:
    """
    Two-stage COI detection:
    1. Fast blocklist check first (no API cost)
    2. Claude fallback for non-blocklist industry signals
    Returns (has_coi, explanation).
    """
    if not abstract:
        return False, ""

    # Stage 1: blocklist
    found, funder = check_coi_blocklist(abstract, title)
    if found:
        return True, f"Funded by or affiliated with {funder}"

    # Stage 2: Claude for subtler signals (grant numbers, author affiliations)
    prompt = f"""Read this dental research abstract. Does it show signs of industry funding
or conflict of interest NOT already obvious from the text (e.g. author employed by a company,
undisclosed grants, company-supplied materials)?

Title: {title}
Abstract: {abstract[:600]}

Reply with JSON only: {{"has_coi": true/false, "explanation": "one sentence or empty string"}}"""
    try:
        resp = client.messages.create(
            model="claude-opus-4-5",
            max_tokens=120,
            messages=[{"role": "user", "content": prompt}]
        )
        text = re.sub(r"```json|```", "", resp.content[0].text).strip()
        data = json.loads(text)
        return data.get("has_coi", False), data.get("explanation", "")
    except Exception:
        return False, ""


# ---------------------------------------------------------------------------
# Embed Cache — disk-backed, up to 500 entries (v3 NEW)
# ---------------------------------------------------------------------------

CACHE_FILE   = os.path.join(os.path.dirname(__file__), "embed_cache.json")
CACHE_MAX    = 500
_embed_cache: dict[str, list[float]] = {}
_cache_lock  = threading.Lock()


def _load_cache():
    global _embed_cache
    try:
        if os.path.exists(CACHE_FILE):
            with open(CACHE_FILE, "r") as f:
                _embed_cache = json.load(f)
    except Exception:
        _embed_cache = {}


def _save_cache():
    try:
        with open(CACHE_FILE, "w") as f:
            json.dump(_embed_cache, f)
    except Exception:
        pass


def _cache_key(text: str) -> str:
    return hashlib.sha256(text.strip().lower().encode()).hexdigest()[:16]


def _get_cached(text: str) -> Optional[list[float]]:
    key = _cache_key(text)
    with _cache_lock:
        return _embed_cache.get(key)


def _set_cached(text: str, vector: list[float]):
    key = _cache_key(text)
    with _cache_lock:
        if len(_embed_cache) >= CACHE_MAX:
            # Evict oldest 50 entries
            keys = list(_embed_cache.keys())
            for k in keys[:50]:
                del _embed_cache[k]
        _embed_cache[key] = vector
    _save_cache()


# Load cache on import
_load_cache()


# ---------------------------------------------------------------------------
# MedCPT Embeddings (with cache)
# ---------------------------------------------------------------------------

HF_QUERY_URL   = "https://api-inference.huggingface.co/models/ncbi/MedCPT-Query-Encoder"
HF_ARTICLE_URL = "https://api-inference.huggingface.co/models/ncbi/MedCPT-Article-Encoder"
HF_HEADERS     = {"Authorization": f"Bearer {HF_API_TOKEN}"}


def embed_query(text: str) -> list[float]:
    """Embed a clinical question using MedCPT Query Encoder (cached)."""
    cached = _get_cached("Q:" + text)
    if cached:
        return cached

    payload = {"inputs": text[:512]}
    for attempt in range(3):
        try:
            r = requests.post(HF_QUERY_URL, headers=HF_HEADERS, json=payload, timeout=30)
            if r.status_code == 503:
                time.sleep(20)
                continue
            r.raise_for_status()
            result = r.json()
            vector = result[0] if isinstance(result, list) and isinstance(result[0], list) else result
            _set_cached("Q:" + text, vector)
            return vector
        except Exception as e:
            if attempt == 2:
                raise RuntimeError(f"MedCPT query embedding failed: {e}")
            time.sleep(5)
    return []


def embed_article(title: str, abstract: str) -> list[float]:
    """Embed a paper using MedCPT Article Encoder (cached)."""
    text = f"{title} {abstract}"[:512]
    cached = _get_cached("A:" + text)
    if cached:
        return cached

    payload = {"inputs": text}
    for attempt in range(3):
        try:
            r = requests.post(HF_ARTICLE_URL, headers=HF_HEADERS, json=payload, timeout=30)
            if r.status_code == 503:
                time.sleep(20)
                continue
            r.raise_for_status()
            result = r.json()
            vector = result[0] if isinstance(result, list) and isinstance(result[0], list) else result
            _set_cached("A:" + text, vector)
            return vector
        except Exception as e:
            if attempt == 2:
                raise RuntimeError(f"MedCPT article embedding failed: {e}")
            time.sleep(5)
    return []


# ---------------------------------------------------------------------------
# PubMed Search
# ---------------------------------------------------------------------------

PUBMED_SEARCH_URL  = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
PUBMED_FETCH_URL   = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi"


def search_pubmed(query: str, max_results: int = 20) -> list[str]:
    params = {
        "db": "pubmed",
        "term": f"{query}[Title/Abstract] AND (endodont*[Title/Abstract] OR pulp[Title/Abstract] OR periapical[Title/Abstract])",
        "retmax": max_results,
        "retmode": "json",
        "sort": "relevance",
    }
    if PUBMED_API_KEY:
        params["api_key"] = PUBMED_API_KEY
    try:
        r = requests.get(PUBMED_SEARCH_URL, params=params, timeout=15)
        r.raise_for_status()
        return r.json().get("esearchresult", {}).get("idlist", [])
    except Exception:
        return []


def fetch_pubmed_details(pmids: list[str]) -> list[dict]:
    if not pmids:
        return []
    params = {
        "db": "pubmed",
        "id": ",".join(pmids),
        "retmode": "xml",
        "rettype": "abstract",
    }
    if PUBMED_API_KEY:
        params["api_key"] = PUBMED_API_KEY
    try:
        r = requests.get(PUBMED_FETCH_URL, params=params, timeout=30)
        r.raise_for_status()
        return parse_pubmed_xml(r.text, pmids)
    except Exception:
        return []


def parse_pubmed_xml(xml_text: str, pmids: list[str]) -> list[dict]:
    papers = []
    articles = re.findall(r"<PubmedArticle>(.*?)</PubmedArticle>", xml_text, re.DOTALL)
    for article in articles:
        try:
            pmid_m   = re.search(r"<PMID[^>]*>(\d+)</PMID>", article)
            pmid     = pmid_m.group(1) if pmid_m else ""
            title_m  = re.search(r"<ArticleTitle>(.*?)</ArticleTitle>", article, re.DOTALL)
            title    = re.sub(r"<[^>]+>", "", title_m.group(1)) if title_m else "Untitled"
            abs_parts = re.findall(r"<AbstractText[^>]*>(.*?)</AbstractText>", article, re.DOTALL)
            abstract  = " ".join(re.sub(r"<[^>]+>", "", p) for p in abs_parts)
            year_m   = re.search(r"<PubDate>.*?<Year>(\d{4})</Year>", article, re.DOTALL)
            year     = int(year_m.group(1)) if year_m else 2000
            journal_m = re.search(r"<ISOAbbreviation>(.*?)</ISOAbbreviation>", article)
            journal  = journal_m.group(1) if journal_m else ""
            pub_types = re.findall(r"<PublicationType[^>]*>(.*?)</PublicationType>", article)
            papers.append({
                "pmid": pmid,
                "title": title.strip(),
                "abstract": abstract.strip(),
                "year": year,
                "journal": journal,
                "pub_types": pub_types,
                "citations": estimate_citations(year, pub_types),
                "follow_up_months": extract_follow_up(abstract),
            })
        except Exception:
            continue
    return papers


def estimate_citations(year: int, pub_types: list[str]) -> int:
    age  = datetime.now().year - year
    base = age * 8
    if any("systematic" in pt.lower() or "meta" in pt.lower() for pt in pub_types):
        base *= 3
    elif any("randomized" in pt.lower() for pt in pub_types):
        base *= 2
    return min(base, 500)


def extract_follow_up(abstract: str) -> int:
    for pattern, mult in [(r"(\d+)\s*year", 12), (r"(\d+)\s*month", 1), (r"(\d+)\s*week", 0.25)]:
        m = re.search(pattern, abstract, re.IGNORECASE)
        if m:
            return int(int(m.group(1)) * mult)
    return 0


# ---------------------------------------------------------------------------
# Currency Filter — flag papers older than threshold (v3 NEW)
# ---------------------------------------------------------------------------

CURRENCY_THRESHOLD_YEARS = 8   # papers older than this are flagged


def apply_currency_filter(papers: list[dict]) -> list[dict]:
    """
    Tag each paper with is_old=True if year < (now - threshold).
    Sort so recent papers appear first within the same grade bucket.
    """
    cutoff = datetime.now().year - CURRENCY_THRESHOLD_YEARS
    for p in papers:
        p["is_old"] = p.get("year", 2000) < cutoff
        p["age_years"] = datetime.now().year - p.get("year", 2000)

    # Re-sort: within same grade bucket, recent papers first
    grade_order = {"A": 0, "B": 1, "C": 2, "D": 3, "E": 4}
    papers.sort(key=lambda p: (
        grade_order.get(p.get("evidence", {}).get("grade", "E"), 4),
        p.get("is_old", False),
        -p.get("year", 2000),
    ))
    return papers


def build_currency_warning(papers: list[dict]) -> str:
    """
    Returns a warning string if the top-ranked papers are predominantly old.
    Used to inject into Q&A answer prompts.
    """
    top10 = papers[:10]
    old_count = sum(1 for p in top10 if p.get("is_old"))
    if old_count >= 6:
        oldest = min(p.get("year", 2026) for p in top10)
        return (
            f"NOTE: {old_count} of the top 10 papers are over {CURRENCY_THRESHOLD_YEARS} years old "
            f"(oldest: {oldest}). Flag this in your answer and note where evidence may have evolved."
        )
    return ""


# ---------------------------------------------------------------------------
# Retraction Check
# ---------------------------------------------------------------------------

def check_retraction(pmid: str, pub_types: list[str]) -> bool:
    retraction_types = {"retracted publication", "retraction of publication", "expression of concern"}
    return any(pt.lower() in retraction_types for pt in pub_types)


# ---------------------------------------------------------------------------
# Evidence Scoring v2 (unchanged from v2)
# ---------------------------------------------------------------------------

STUDY_DESIGN_SCORES = {
    "systematic review": 40, "meta-analysis": 40,
    "randomized controlled trial": 35, "rct": 35,
    "prospective cohort": 28, "retrospective cohort": 22,
    "case-control": 18, "cross-sectional": 14,
    "case series": 10, "case report": 6,
    "expert opinion": 4, "in vitro": 8, "animal study": 8,
}


def classify_study_design(pub_types: list[str], abstract: str) -> tuple[str, int]:
    text = " ".join(pub_types).lower() + " " + abstract[:300].lower()
    for design, score in STUDY_DESIGN_SCORES.items():
        if design in text:
            return design.title(), score
    return "Observational", 12


def score_recency(year: int) -> float:
    age = datetime.now().year - year
    if age <= 3:   return 20
    if age <= 5:   return 17
    if age <= 8:   return 13
    if age <= 12:  return 8
    if age <= 20:  return 4
    return 1


def score_citations(count: int) -> float:
    if count >= 200: return 20
    if count >= 100: return 17
    if count >= 50:  return 13
    if count >= 20:  return 9
    if count >= 5:   return 5
    return 2


def score_follow_up(months: int) -> float:
    if months >= 60: return 20
    if months >= 24: return 16
    if months >= 12: return 12
    if months >= 6:  return 7
    if months >= 1:  return 4
    return 0


def score_risk_of_bias(abstract: str, design: str) -> int:
    if "randomized" not in design.lower() and "rct" not in design.lower():
        return 0
    criteria = [
        (r"random(iz|is)ation|random sequence", 5),
        (r"alloc.*concealment|concealed allocation", 5),
        (r"blind(ed|ing)|mask(ed|ing)", 5),
        (r"intention.to.treat|ITT analysis", 5),
    ]
    return sum(pts for pat, pts in criteria if re.search(pat, abstract, re.IGNORECASE))


def score_amstar2(abstract: str, design: str) -> int:
    if "systematic" not in design.lower() and "meta" not in design.lower():
        return 0
    criteria = [
        (r"pico|research question|inclusion criteria", 3),
        (r"search.*database|medline|embase|cochrane", 4),
        (r"duplicate|two.*review|independent.*screen", 3),
        (r"risk of bias|quality assess|methodol.*quality", 4),
        (r"heterogen|i.squared|i²|forest plot", 4),
        (r"publication bias|funnel plot|egger", 4),
    ]
    return sum(pts for pat, pts in criteria if re.search(pat, abstract.lower()))


def score_to_grade(score: int) -> str:
    if score >= 75: return "A"
    if score >= 60: return "B"
    if score >= 45: return "C"
    if score >= 30: return "D"
    return "E"


def calculate_evidence_score(paper: dict, has_coi: bool = False) -> dict:
    design_label, design_score = classify_study_design(
        paper.get("pub_types", []), paper.get("abstract", ""))
    recency_score  = score_recency(paper.get("year", 2000))
    citation_score = score_citations(paper.get("citations", 0))
    follow_up_score = score_follow_up(paper.get("follow_up_months", 0))
    base_score = design_score + recency_score + citation_score + follow_up_score
    rob_bonus    = score_risk_of_bias(paper.get("abstract", ""), design_label)
    amstar_bonus = score_amstar2(paper.get("abstract", ""), design_label)
    total = base_score + rob_bonus + amstar_bonus
    coi_penalty = int(total * 0.15) if has_coi else 0
    total -= coi_penalty
    normalized = min(int((total / 142) * 100), 100)
    return {
        "score": normalized, "design": design_label,
        "design_score": design_score, "recency_score": recency_score,
        "citation_score": citation_score, "follow_up_score": follow_up_score,
        "rob_bonus": rob_bonus, "amstar_bonus": amstar_bonus,
        "coi_penalty": coi_penalty, "grade": score_to_grade(normalized),
    }


def detect_outliers(papers: list[dict]) -> list[dict]:
    if len(papers) < 4:
        return papers
    scores = [p.get("evidence", {}).get("score", 50) for p in papers]
    mean = sum(scores) / len(scores)
    std  = (sum((s - mean) ** 2 for s in scores) / len(scores)) ** 0.5
    for p in papers:
        p["is_outlier"] = abs(p.get("evidence", {}).get("score", 50) - mean) > 1.5 * std
    return papers


# ---------------------------------------------------------------------------
# Intent Classifier — Claude-based (v3 NEW, replaces regex)
# ---------------------------------------------------------------------------

_intent_cache: dict[str, str] = {}
_intent_lock  = threading.Lock()


def classify_intent(query: str) -> str:
    """
    Use Claude to classify query intent into one of three modes.
    Falls back to 'qa' on any error. Results cached in memory.
    Cost: ~$0.001 per call, ~200ms.
    """
    query_lower = query.lower().strip()
    with _intent_lock:
        if query_lower in _intent_cache:
            return _intent_cache[query_lower]

    prompt = f"""Classify this endodontic query into exactly one category.

Query: "{query}"

Categories:
- literature_search: User wants a list of research papers (e.g. "find papers on", "top studies", "what research exists", "show me evidence on", "literature review of")
- deep_learning: User wants a presentation, lecture, or educational session (e.g. "create a presentation", "teach me about", "30-minute session on", "deep dive into", "comprehensive overview of")
- qa: User wants a direct clinical answer or explanation (everything else)

Reply with ONLY one word: literature_search, deep_learning, or qa"""

    try:
        resp = client.messages.create(
            model="claude-opus-4-5",
            max_tokens=10,
            messages=[{"role": "user", "content": prompt}]
        )
        intent = resp.content[0].text.strip().lower()
        if intent not in ("literature_search", "deep_learning", "qa"):
            intent = "qa"
    except Exception:
        intent = "qa"

    with _intent_lock:
        _intent_cache[query_lower] = intent
    return intent


# Keep old name as alias for backward compat with app.py
detect_intent = classify_intent


# ---------------------------------------------------------------------------
# Evidence Pipeline
# ---------------------------------------------------------------------------

def build_evidence_base(
    query: str,
    max_papers: int = 20,
    abort_event: Optional[threading.Event] = None,
    progress_callback=None,
    db_search_fn=None,
) -> list[dict]:
    papers, pmids_seen = [], set()

    def _p(msg, pct):
        if progress_callback: progress_callback(msg, pct)

    _p("Searching local library...", 5)
    if db_search_fn:
        try:
            for p in db_search_fn(query, limit=max_papers):
                if p["pmid"] not in pmids_seen:
                    papers.append(p); pmids_seen.add(p["pmid"])
        except Exception:
            pass

    if abort_event and abort_event.is_set():
        return papers

    _p("Searching PubMed...", 15)
    needed = max(0, max_papers - len(papers))
    if needed > 0:
        pmids  = search_pubmed(query, max_results=needed + 10)
        new_ids = [p for p in pmids if p not in pmids_seen]
        for p in fetch_pubmed_details(new_ids[:needed + 5]):
            if p["pmid"] not in pmids_seen:
                papers.append(p); pmids_seen.add(p["pmid"])

    if abort_event and abort_event.is_set():
        return papers

    _p("Checking retractions...", 35)
    papers = [p for p in papers if not check_retraction(p["pmid"], p.get("pub_types", []))]

    _p("Scoring evidence quality...", 50)
    for paper in papers:
        if abort_event and abort_event.is_set():
            break
        has_coi, coi_note = detect_coi(paper.get("abstract", ""), paper.get("title", ""))
        paper["has_coi"]  = has_coi
        paper["coi_note"] = coi_note
        paper["evidence"] = calculate_evidence_score(paper, has_coi)

    papers.sort(key=lambda p: p.get("evidence", {}).get("score", 0), reverse=True)
    papers = detect_outliers(papers)

    # v3: apply currency filter
    papers = apply_currency_filter(papers)

    _p("Evidence pipeline complete.", 70)
    return papers[:max_papers]


def build_expanded_evidence_base(
    topic: str,
    duration_minutes: int,
    abort_event: Optional[threading.Event] = None,
    progress_callback=None,
    db_search_fn=None,
) -> list[dict]:
    paper_targets = {5: 20, 10: 30, 15: 40, 20: 50, 30: 70, 45: 100, 60: 130}
    target = paper_targets.get(duration_minutes, 50)

    def _p(msg, pct):
        if progress_callback: progress_callback(msg, pct)

    _p("Generating search strategy...", 5)
    try:
        resp = client.messages.create(
            model="claude-opus-4-5",
            max_tokens=200,
            messages=[{"role": "user", "content":
                f'Generate 5 PubMed search terms for a literature search on: {topic}\n'
                f'Return ONLY a JSON array of strings.'}]
        )
        search_terms = json.loads(re.sub(r"```json|```", "", resp.content[0].text).strip())
    except Exception:
        search_terms = [topic]

    all_papers, pmids_seen = [], set()
    per_term = max(10, target // len(search_terms))

    for i, term in enumerate(search_terms):
        if abort_event and abort_event.is_set(): break
        _p(f"Searching: {term}...", int(10 + (i / len(search_terms)) * 40))
        pmids = search_pubmed(term, max_results=per_term)
        for p in fetch_pubmed_details([x for x in pmids if x not in pmids_seen]):
            if p["pmid"] not in pmids_seen:
                all_papers.append(p); pmids_seen.add(p["pmid"])
        time.sleep(0.3)

    _p("Filtering and scoring...", 55)
    all_papers = [p for p in all_papers if not check_retraction(p["pmid"], p.get("pub_types", []))]
    for paper in all_papers:
        if abort_event and abort_event.is_set(): break
        has_coi, coi_note = detect_coi(paper.get("abstract", ""), paper.get("title", ""))
        paper["has_coi"]  = has_coi
        paper["coi_note"] = coi_note
        paper["evidence"] = calculate_evidence_score(paper, has_coi)

    all_papers.sort(key=lambda p: p.get("evidence", {}).get("score", 0), reverse=True)
    all_papers = detect_outliers(all_papers)
    all_papers = apply_currency_filter(all_papers)

    _p("Evidence base ready.", 70)
    return all_papers[:target]


# ---------------------------------------------------------------------------
# Q&A Mode (v3: currency warning injected into prompt)
# ---------------------------------------------------------------------------

def answer_clinical_question(
    query: str,
    papers: list[dict],
    abort_event: Optional[threading.Event] = None,
    progress_callback=None,
) -> dict:
    if abort_event and abort_event.is_set():
        return {"answer": "", "papers": papers}
    if progress_callback:
        progress_callback("Generating answer...", 80)

    # Build currency warning for prompt injection
    currency_warning = build_currency_warning(papers)

    paper_summaries = []
    for i, p in enumerate(papers[:12]):
        ev      = p.get("evidence", {})
        coi_tag = " [INDUSTRY FUNDED]" if p.get("has_coi") else ""
        old_tag = f" [OLDER EVIDENCE — {p.get('age_years', '?')} yrs]" if p.get("is_old") else ""
        out_tag = " [OUTLIER]" if p.get("is_outlier") else ""
        paper_summaries.append(
            f"[{i+1}] {p['title']} ({p['year']}) — Grade {ev.get('grade','?')}{coi_tag}{old_tag}{out_tag}\n"
            f"    {p.get('abstract','')[:300]}..."
        )

    system_prompt = """You are an expert endodontist providing evidence-based clinical guidance.
Synthesize the provided literature to answer the clinical question.
Be concise, specific, and clinically actionable.
Cite papers by number like [1], [2], [3].
Note when evidence is weak, conflicting, industry-funded, or outdated.
Do not reproduce any text verbatim from the abstracts."""

    user_prompt = f"""Clinical question: {query}

{currency_warning}

Evidence base:
{"".join(paper_summaries)}

Provide:
1. Direct answer (2-3 sentences)
2. Evidence summary (what the literature shows)
3. Clinical recommendation
4. Caveats — especially note any papers flagged OLDER EVIDENCE or INDUSTRY FUNDED"""

    try:
        resp = client.messages.create(
            model="claude-opus-4-5",
            max_tokens=1200,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}]
        )
        answer = resp.content[0].text
    except Exception as e:
        answer = f"Error generating answer: {e}"

    if progress_callback:
        progress_callback("Complete.", 100)
    return {"answer": answer, "papers": papers[:12]}


# ---------------------------------------------------------------------------
# Literature Search Mode
# ---------------------------------------------------------------------------

def run_literature_search(
    query: str,
    top_n: int = 20,
    abort_event: Optional[threading.Event] = None,
    progress_callback=None,
    db_search_fn=None,
) -> list[dict]:
    papers = build_evidence_base(
        query, max_papers=top_n, abort_event=abort_event,
        progress_callback=progress_callback, db_search_fn=db_search_fn
    )
    if abort_event and abort_event.is_set():
        return papers
    if progress_callback:
        progress_callback("Generating clinical interpretations...", 75)

    titles_block = "\n".join(
        f"[{i+1}] {p['title']} ({p['year']}): {p.get('abstract','')[:250]}"
        for i, p in enumerate(papers)
    )
    try:
        resp = client.messages.create(
            model="claude-opus-4-5",
            max_tokens=2000,
            messages=[{"role": "user", "content":
                f"For each endodontic paper, write one sentence: the key clinical takeaway for a practicing endodontist.\n\n"
                f"{titles_block}\n\nReturn ONLY a JSON array of strings. No verbatim quotes from abstracts."}]
        )
        interps = json.loads(re.sub(r"```json|```", "", resp.content[0].text).strip())
        for i, p in enumerate(papers):
            p["clinical_interpretation"] = interps[i] if i < len(interps) else ""
    except Exception:
        for p in papers:
            p["clinical_interpretation"] = "See abstract for details."

    if progress_callback:
        progress_callback("Literature search complete.", 100)
    return papers


# ---------------------------------------------------------------------------
# Deep Learning Mode
# ---------------------------------------------------------------------------

DURATION_CONFIG = {
    5:  {"slides": 6,  "narration_words": 750,  "sections": 3},
    10: {"slides": 10, "narration_words": 1500, "sections": 4},
    15: {"slides": 14, "narration_words": 2250, "sections": 5},
    20: {"slides": 18, "narration_words": 3000, "sections": 6},
    30: {"slides": 25, "narration_words": 4500, "sections": 7},
    45: {"slides": 35, "narration_words": 6750, "sections": 8},
    60: {"slides": 45, "narration_words": 9000, "sections": 10},
}


def generate_deep_learning_content(
    topic: str,
    duration_minutes: int,
    papers: list[dict],
    include_word_report: bool = False,
    abort_event: Optional[threading.Event] = None,
    progress_callback=None,
) -> dict:
    config           = DURATION_CONFIG.get(duration_minutes, DURATION_CONFIG[20])
    n_slides         = config["slides"]
    target_words     = config["narration_words"]
    n_sections       = config["sections"]
    words_per_section = target_words // n_sections

    def _p(msg, pct):
        if progress_callback: progress_callback(msg, pct)

    _p("Planning presentation structure...", 72)

    try:
        resp = client.messages.create(
            model="claude-opus-4-5",
            max_tokens=800,
            messages=[{"role": "user", "content":
                f"Create a {duration_minutes}-minute endodontic educational presentation outline on: {topic}\n"
                f"Requirements: {n_sections} sections, {n_slides} total slides, target audience: endodontists/residents.\n"
                f'Return ONLY JSON: {{"title":"...","learning_objectives":["..."],"sections":[{{"title":"...","slides":N,"key_points":["..."]}}]}}'}]
        )
        outline = json.loads(re.sub(r"```json|```", "", resp.content[0].text).strip())
    except Exception:
        outline = {
            "title": topic,
            "learning_objectives": ["Understand current evidence", "Apply clinical guidelines"],
            "sections": [{"title": topic, "slides": n_slides, "key_points": []}]
        }

    if abort_event and abort_event.is_set():
        return {"outline": outline, "slides": [], "narration": ""}

    top_papers = papers[:30]
    evidence_summary = [
        f"• {p['title']} ({p['year']}) — Grade {p.get('evidence',{}).get('grade','?')}"
        f"{'  [COI]' if p.get('has_coi') else ''}{'  [OLDER]' if p.get('is_old') else ''}\n"
        f"  {p.get('abstract','')[:200]}..."
        for p in top_papers[:15]
    ]

    all_slides, all_narration = [], []
    for sec_idx, section in enumerate(outline.get("sections", [])):
        if abort_event and abort_event.is_set(): break
        _p(f"Generating: {section['title']}...", int(74 + (sec_idx / len(outline["sections"])) * 20))
        try:
            resp = client.messages.create(
                model="claude-opus-4-5",
                max_tokens=2500,
                messages=[{"role": "user", "content":
                    f"Generate slide content and narration for an endodontic presentation section.\n"
                    f"Presentation: {outline['title']}\nSection: {section['title']}\n"
                    f"Slides: {section.get('slides',3)}, Narration target: {words_per_section} words\n"
                    f"Key points: {json.dumps(section.get('key_points',[]))}\n\n"
                    f"Evidence:\n{chr(10).join(evidence_summary[:8])}\n\n"
                    f'Return ONLY JSON: {{"slides":[{{"title":"...","bullets":["..."],"speaker_note":"..."}}],"narration":"..."}}\n'
                    f"Narration ~{words_per_section} words. Written for spoken delivery. No verbatim quotes."}]
            )
            sec = json.loads(re.sub(r"```json|```", "", resp.content[0].text).strip())
            all_slides.extend(sec.get("slides", []))
            all_narration.append(sec.get("narration", ""))
        except Exception:
            all_slides.append({"title": section["title"], "bullets": section.get("key_points", [])})
            all_narration.append(f"Section on {section['title']}.")

    full_narration = "\n\n".join(all_narration)
    result = {
        "outline": outline,
        "slides": all_slides,
        "narration": full_narration,
        "word_count": len(full_narration.split()),
        "target_words": target_words,
        "duration_minutes": duration_minutes,
        "papers_used": len(top_papers),
        "top_papers": top_papers,
    }
    if include_word_report:
        result["word_report_content"] = build_word_report_content(result, topic, papers)

    _p("Complete.", 100)
    return result


def build_word_report_content(result: dict, topic: str, papers: list[dict]) -> dict:
    return {
        "title": result["outline"].get("title", topic),
        "date": datetime.now().strftime("%B %d, %Y"),
        "objectives": result["outline"].get("learning_objectives", []),
        "sections": [
            {"heading": s.get("title",""), "bullets": s.get("bullets",[]), "narration": ""}
            for s in result.get("slides", [])
        ],
        "references": [
            {
                "rank": i + 1,
                "pmid": p.get("pmid"),
                "title": p.get("title"),
                "year": p.get("year"),
                "journal": p.get("journal"),
                "grade": p.get("evidence", {}).get("grade", "?"),
                "score": p.get("evidence", {}).get("score", 0),
                "is_old": p.get("is_old", False),
                "has_coi": p.get("has_coi", False),
            }
            for i, p in enumerate(papers[:30])
        ],
    }


# ---------------------------------------------------------------------------
# Cost Estimation
# ---------------------------------------------------------------------------

COST_PER_1K_INPUT  = 0.003
COST_PER_1K_OUTPUT = 0.015
TTS_COST_PER_CHAR  = 0.000015


def estimate_job_cost(mode: str, query: str, duration_minutes: int = 0, top_n: int = 20) -> dict:
    if mode == "qa":
        input_tokens, output_tokens, tts_chars, est_minutes = 2000, 600, 0, 0.5
    elif mode == "literature_search":
        input_tokens  = 500 + top_n * 300
        output_tokens = top_n * 60
        tts_chars, est_minutes = 0, 1.5
    elif mode == "deep_learning":
        cfg = DURATION_CONFIG.get(duration_minutes, DURATION_CONFIG[20])
        input_tokens  = 2000 + cfg["sections"] * 2000
        output_tokens = cfg["sections"] * 800 + cfg["narration_words"] // 4
        tts_chars     = cfg["narration_words"] * 5
        est_minutes   = 2 + duration_minutes * 0.3
    else:
        input_tokens, output_tokens, tts_chars, est_minutes = 1000, 500, 0, 1

    llm_cost  = (input_tokens / 1000 * COST_PER_1K_INPUT) + (output_tokens / 1000 * COST_PER_1K_OUTPUT)
    tts_cost  = tts_chars * TTS_COST_PER_CHAR
    return {
        "llm_cost": round(llm_cost, 3),
        "tts_cost": round(tts_cost, 3),
        "total_cost": round(llm_cost + tts_cost, 3),
        "estimated_minutes": round(est_minutes, 1),
    }
