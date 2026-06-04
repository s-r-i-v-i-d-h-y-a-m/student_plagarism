#!/usr/bin/env python3
"""
segment.py — Stage 1 (fully local, no API calls)

Lab manual  (--type lab):
    Regex-based task extraction — finds task headings, groups text under each.

Student PDF (--type student):
    Sentence-transformer semantic similarity.
    Each student page is embedded and compared against every task description.
    The similarity score IS the text evaluation score — segmentation and text
    eval happen in a single pass with no separate evaluation step needed.

    Two scores are computed per task:
        procedure_score  — similarity vs task description (did they do the right thing?)
        explanation_score — similarity vs expected outputs (did they explain it correctly?)

Rubric (--generate-rubric, --type lab only):
    Local heuristic: weights by number of expected outputs + task position.
    No API call needed.

First run downloads ~80MB model (all-MiniLM-L6-v2), cached after.
"""

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

# ── Constants ─────────────────────────────────────────────────────────────────

MODEL_NAME = "all-MiniLM-L6-v2"

# Pages whose best task similarity falls below this go to "unmatched"
SIMILARITY_THRESHOLD = 0.20

# Average top-k page similarities to get the task score (reduces noise)
TOP_K_PAGES = 3

TOTAL_MARKS = 10.0

# Matches explicit task headings — "Task" prefix is REQUIRED to avoid false
# positives like version numbers (20.04) or IP addresses.
# Captures: group 1 = task ID, group 2 (optional) = inline description after ":"
# Handles "Task 1.1A", "Task 1.1 A", "Task 1.1 A : Sniff IP packets..."
TASK_HEADING_RE = re.compile(
    r'\bTask\s+(\d+\.\d+\s*[A-Za-z]?(?:\s*[-–]?\s*[A-Za-z]+)*)(?:\s*[:–]\s*(.+))?',
    re.IGNORECASE
)


# ── Helpers ───────────────────────────────────────────────────────────────────

def normalize_task_id(raw):
    """'1.1 A' -> '1.1A', '1.1 B ICMP' -> '1.1B-ICMP', '1.1 B - HTML' -> '1.1B-HTML'"""
    s = raw.strip().upper()
    # Collapse spaces/hyphens around explicit hyphen/dash: "B - ICMP" -> "B-ICMP"
    s = re.sub(r'\s*[-–]\s*', '-', s)
    # Collapse space between digit and letter suffix: "1.1 B" -> "1.1B"
    s = re.sub(r'(\d)\s+([A-Z])', r'\1\2', s)
    # Collapse space between letter suffix and next word: "1.1B ICMP" -> "1.1B-ICMP"
    s = re.sub(r'([A-Z])\s+([A-Z])', r'\1-\2', s)
    return s


def find_task_heading(text, known_ids):
    """Return the first known task ID explicitly mentioned in text, or None.

    Tries the full normalized candidate first, then progressively shorter
    prefixes so 'Task 1.1B ICMP extra words' still matches '1.1B-ICMP'.
    """
    for m in TASK_HEADING_RE.finditer(text):
        candidate = normalize_task_id(m.group(1))
        if candidate in known_ids:
            return candidate
        # Try prefix matches: "1.1B-ICMP-EXTRA" -> try "1.1B-ICMP", then "1.1B"
        parts = candidate.split('-')
        for length in range(len(parts) - 1, 0, -1):
            shorter = '-'.join(parts[:length])
            if shorter in known_ids:
                return shorter
    return None


def load_model():
    from sentence_transformers import SentenceTransformer
    print(f"  Loading embedding model ({MODEL_NAME})...", end=" ", flush=True)
    model = SentenceTransformer(MODEL_NAME)
    print("ready")
    return model


# ── Lab manual: regex extraction ──────────────────────────────────────────────

def extract_lab_tasks_regex(ingested):
    """
    Walk pages in order, use finditer to catch ALL task headings per page.
    Extracts description from the heading line itself ("Task 1.1 A : <desc>").
    No model or API needed.
    """
    pages = ingested["pages"]
    task_order = []
    task_text  = {}   # task_id -> accumulated body text
    task_desc  = {}   # task_id -> inline description from heading line
    current_task = None

    for page in pages:
        if page["page_num"] == 1:
            continue  # skip table of contents
        text = page["text"].strip()

        for m in TASK_HEADING_RE.finditer(text):
            tid = normalize_task_id(m.group(1))
            inline_desc = (m.group(2) or "").strip()
            # Strip trailing boilerplate like page numbers or "using Scapy"
            inline_desc = inline_desc.split('\n')[0].strip()

            if tid not in task_text:
                task_order.append(tid)
                task_text[tid] = ""
                task_desc[tid] = inline_desc or f"Task {tid}"
            elif inline_desc and task_desc[tid] == f"Task {tid}":
                task_desc[tid] = inline_desc

            current_task = tid

        if current_task:
            task_text[current_task] += text + "\n"

    # Drop section-header tasks: any task whose ID is a strict prefix of another
    # task ID is a grouping header (e.g. "1.1" when "1.1A" and "1.1B" exist).
    leaf_ids = [t for t in task_order
                if not any(other != t and other.startswith(t) for other in task_order)]
    dropped = [t for t in task_order if t not in leaf_ids]
    if dropped:
        print(f"  Dropped section headers (have sub-tasks): {dropped}")
    task_order = leaf_ids

    tasks = {}
    for tid in task_order:
        body = task_text.get(tid, "")
        outputs = []
        for line in body.split('\n'):
            l = line.strip()
            if l and len(l) > 15 and any(k in l.lower() for k in
                    ['screenshot', 'terminal', 'wireshark', 'output',
                     'provide', 'observe', 'demonstrate', 'run']):
                outputs.append(l)
        tasks[tid] = {
            "description": task_desc.get(tid, f"Task {tid}"),
            "expected_outputs": outputs[:4] if outputs else ["screenshot of output", "explanation of observation"],
            "text": body[:3000],
        }

    print(f"  Tasks found via regex: {task_order}")
    return {
        "source": ingested["source"],
        "type": "lab",
        "tasks": tasks,
    }


# ── Rubric: local heuristic ───────────────────────────────────────────────────

def generate_rubric_local(lab_result):
    """
    Distribute TOTAL_MARKS across tasks weighted by:
      - Number of expected outputs (more = harder = more marks)
      - Task position (later tasks tend to build on earlier ones)
    """
    tasks = lab_result["tasks"]
    task_ids = list(tasks.keys())
    n = len(task_ids)

    weights = {}
    for i, tid in enumerate(task_ids):
        n_out = len(tasks[tid].get("expected_outputs", []))
        weights[tid] = 1.0 + 0.4 * n_out + 0.3 * i

    total_w = sum(weights.values())
    rubric = {}
    for i, (tid, w) in enumerate(weights.items()):
        marks = round(TOTAL_MARKS * w / total_w, 2)
        n_out = len(tasks[tid].get("expected_outputs", []))
        rubric[tid] = {
            "marks": marks,
            "rationale": (
                f"Task {i+1}/{n}: weighted by {n_out} expected output(s) "
                f"and position in lab (later tasks are more complex)."
            ),
            "criteria": [
                "High semantic similarity to expected task content with clear evidence (similarity ≥ 0.7)",
                "Partial coverage of task content (similarity 0.4–0.7)",
                "Missing or incorrect submission (similarity < 0.4)",
            ],
        }

    # Fix floating-point drift so total is exactly TOTAL_MARKS
    drift = round(TOTAL_MARKS - sum(r["marks"] for r in rubric.values()), 2)
    if drift and task_ids:
        rubric[task_ids[-1]]["marks"] = round(rubric[task_ids[-1]]["marks"] + drift, 2)

    total = sum(r["marks"] for r in rubric.values())
    print(f"  Rubric: {n} tasks, {total} marks total")
    for tid, r in rubric.items():
        print(f"    {tid}: {r['marks']} marks — {r['rationale'][:70]}")

    return {"total_marks": TOTAL_MARKS, "rubric": rubric}


# ── Lab output enrichment via Groq ────────────────────────────────────────────

ENRICH_PROMPT = """You are a university lab instructor reviewing a Computer Network Security lab task.

Task ID: {task_id}
Task description: {description}
Lab manual text for this task:
{text}

Your job: write a 2–3 sentence description of what a CORRECT student submission should demonstrate in terms of observable results. Focus only on:
- What the terminal output should show (values, formats, TTL increments, packet fields, etc.)
- What Wireshark captures should contain (packet types, headers, fields visible)
- What insight the student's written explanation should convey

Do NOT include setup steps, commands to run, or instructions. Only describe what correct output looks like.
Return plain prose only — no bullet points, no headers."""

ENRICH_MODEL   = "llama-3.3-70b-versatile"
ENRICH_DELAY   = 1.5  # seconds between calls (Groq free tier)


def enrich_expected_outputs(lab_result: dict) -> dict:
    """Replace procedural bullet-points in expected_outputs with synthesized
    descriptions of what correct student output should look like.
    Requires GROQ_API_KEY in environment.
    """
    try:
        from groq import Groq
    except ImportError:
        print("  [warn] groq package not installed — skipping output enrichment", file=sys.stderr)
        return lab_result

    try:
        client = Groq()
    except Exception as e:
        print(f"  [warn] Could not init Groq client ({e}) — skipping enrichment", file=sys.stderr)
        return lab_result

    tasks = lab_result["tasks"]
    print(f"  Enriching expected_outputs for {len(tasks)} tasks via Groq...")

    for tid, task in tasks.items():
        prompt = ENRICH_PROMPT.format(
            task_id=tid,
            description=task.get("description", ""),
            text=task.get("text", "")[:3000],
        )
        try:
            resp = client.chat.completions.create(
                model=ENRICH_MODEL,
                max_tokens=256,
                temperature=0.2,
                messages=[{"role": "user", "content": prompt}],
            )
            enriched = resp.choices[0].message.content.strip()
            task["expected_outputs"] = [enriched]
            print(f"    {tid}: enriched ({len(enriched)} chars)")
            time.sleep(ENRICH_DELAY)
        except Exception as e:
            print(f"    [warn] enrichment failed for {tid}: {e}", file=sys.stderr)

    return lab_result


# ── Student: sentence-transformer segmentation + scoring ─────────────────────

def segment_student_local(ingested, tasks_json):
    """
    Single-pass segmentation + text evaluation using sentence-transformers.

    For each task, computes:
      procedure_score   — how well student pages match the task description
      explanation_score — how well student pages match the expected outputs

    Image-only pages are assigned to the nearest preceding task by proximity.
    """
    model = load_model()
    task_ids = list(tasks_json["tasks"].keys())

    # Build two reference texts per task
    desc_texts = []      # for procedure score
    output_texts = []    # for explanation score
    for tid in task_ids:
        t = tasks_json["tasks"][tid]
        desc_texts.append(t.get("description", tid))
        outputs = t.get("expected_outputs", [])
        output_texts.append(" ".join(outputs) if outputs else t.get("description", tid))

    # Embed task references
    desc_emb   = model.encode(desc_texts,   normalize_embeddings=True)    # [T, d]
    output_emb = model.encode(output_texts, normalize_embeddings=True)    # [T, d]

    # Collect pages with text
    pages = ingested["pages"]
    text_pages = [(p["page_num"], p["text"].strip()) for p in pages if p["text"].strip()]
    all_page_images = {p["page_num"]: [img["path"] for img in p.get("images", [])] for p in pages}

    result_tasks = {tid: {"text_chunks": [], "image_paths": [],
                           "_proc_sims": [], "_expl_sims": []} for tid in task_ids}
    page_task_map = {}  # page_num -> assigned task_id

    if text_pages:
        page_nums, page_texts = zip(*text_pages)
        page_emb = model.encode(list(page_texts), normalize_embeddings=True)  # [P, d]

        proc_sim = desc_emb   @ page_emb.T   # [T, P]
        expl_sim = output_emb @ page_emb.T   # [T, P]

        for pi, (pnum, ptext) in enumerate(zip(page_nums, page_texts)):
            # Explicit heading takes priority over similarity
            explicit = find_task_heading(ptext, task_ids)
            if explicit:
                assigned = explicit
            else:
                best_t = int(np.argmax(proc_sim[:, pi]))
                if float(proc_sim[best_t, pi]) < SIMILARITY_THRESHOLD:
                    # Too dissimilar to any task — unmatched
                    page_task_map[pnum] = None
                    continue
                assigned = task_ids[best_t]

            page_task_map[pnum] = assigned
            task_idx = task_ids.index(assigned)
            result_tasks[assigned]["text_chunks"].append(ptext)
            result_tasks[assigned]["image_paths"].extend(all_page_images.get(pnum, []))
            result_tasks[assigned]["_proc_sims"].append(float(proc_sim[task_idx, pi]))
            result_tasks[assigned]["_expl_sims"].append(float(expl_sim[task_idx, pi]))

    # Proximity assignment for image-only pages
    unmatched = []
    last_task = None
    for page in pages:
        pnum = page["page_num"]
        has_text = bool(page["text"].strip())
        images = all_page_images.get(pnum, [])

        if pnum in page_task_map:
            if page_task_map[pnum]:
                last_task = page_task_map[pnum]
            else:
                unmatched.append({"page_num": pnum, "reason": "low similarity to all tasks"})
        elif not has_text and images and last_task:
            # Image-only page: absorb into last matched task
            result_tasks[last_task]["image_paths"].extend(images)
        elif not has_text and images:
            unmatched.append({"page_num": pnum, "reason": "image-only, no preceding task context"})
        elif not has_text:
            unmatched.append({"page_num": pnum, "reason": "empty page"})

    # Compute final scores and clean up
    for tid in task_ids:
        proc_sims = sorted(result_tasks[tid]["_proc_sims"], reverse=True)[:TOP_K_PAGES]
        expl_sims = sorted(result_tasks[tid]["_expl_sims"], reverse=True)[:TOP_K_PAGES]
        result_tasks[tid]["procedure_score"]    = round(float(np.mean(proc_sims)), 4) if proc_sims else 0.0
        result_tasks[tid]["explanation_score"]  = round(float(np.mean(expl_sims)), 4) if expl_sims else 0.0
        del result_tasks[tid]["_proc_sims"]
        del result_tasks[tid]["_expl_sims"]

    # Drop tasks with no content
    submitted = {tid: t for tid, t in result_tasks.items() if t["text_chunks"] or t["image_paths"]}

    print(f"  Tasks mapped: {list(submitted.keys())}")
    if unmatched:
        print(f"  Unmatched pages: {[u['page_num'] for u in unmatched]}")
    for tid, t in submitted.items():
        print(f"    {tid}: proc={t['procedure_score']:.2f}  expl={t['explanation_score']:.2f}  "
              f"chunks={len(t['text_chunks'])}  images={len(t['image_paths'])}")

    return {
        "source": ingested["source"],
        "type": "student",
        "tasks": submitted,
        "unmatched": unmatched,
    }


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Segment an ingested PDF JSON into tasks (local, no API).")
    parser.add_argument("ingested_json", help="Path to <stem>_ingested.json from ingest.py")
    parser.add_argument("--type", choices=["lab", "student"], required=True)
    parser.add_argument("--tasks-json", help="Path to lab_segmented.json (required for --type student)")
    parser.add_argument("--generate-rubric", action="store_true",
                        help="After --type lab: generate a local heuristic rubric")
    parser.add_argument("--enrich-outputs", action="store_true",
                        help="After --type lab: call Groq to synthesize proper expected_outputs descriptions")
    args = parser.parse_args()

    ingested_path = Path(args.ingested_json)
    with open(ingested_path, encoding="utf-8") as f:
        ingested = json.load(f)

    if args.type == "lab":
        result = extract_lab_tasks_regex(ingested)
        if args.enrich_outputs:
            result = enrich_expected_outputs(result)
    else:
        if not args.tasks_json:
            print("Error: --tasks-json is required for --type student", file=sys.stderr)
            sys.exit(1)
        with open(args.tasks_json, encoding="utf-8") as f:
            tasks_json = json.load(f)
        result = segment_student_local(ingested, tasks_json)

    out_path = ingested_path.parent / ingested_path.name.replace("_ingested.json", "_segmented.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)
    print(f"\nSaved: {out_path}")

    if args.type == "lab" and args.generate_rubric:
        rubric = generate_rubric_local(result)
        rubric_path = out_path.parent / "rubric.json"
        with open(rubric_path, "w", encoding="utf-8") as f:
            json.dump(rubric, f, indent=2)
        print(f"Rubric saved: {rubric_path}")
