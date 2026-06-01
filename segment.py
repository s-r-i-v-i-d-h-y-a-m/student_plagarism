#!/usr/bin/env python3
"""
segment.py — Stage 1
Takes ingested JSON from ingest.py, calls Claude Haiku to semantically
map each page's content to known task IDs from the lab manual.

Usage:
    # Segment a student PDF (requires lab task schema):
    python3 segment.py <ingested.json> --type student --tasks-json <lab_tasks.json>

    # Segment the lab manual itself (to extract task schema):
    python3 segment.py <ingested.json> --type lab

Output structure (student):
{
  "source": "filename.pdf",
  "type": "student",
  "tasks": {
    "1.1A": {
      "text_chunks": ["..."],
      "images": ["path/to/img.png", ...]
    },
    "1.1B-ICMP": { ... },
    ...
  },
  "unmatched": [
    { "page_num": N, "reason": "cover page / intro" }
  ]
}

Output structure (lab manual):
{
  "source": "filename.pdf",
  "type": "lab",
  "tasks": {
    "1.1A": {
      "description": "Sniff IP packets using Scapy",
      "expected_outputs": ["Wireshark screenshot showing captured packets", ...],
      "text": "..."
    },
    ...
  }
}
"""

import argparse
import json
import os
import sys
from pathlib import Path

from groq import Groq

# ── Prompts ──────────────────────────────────────────────────────────────────

LAB_SEGMENTATION_PROMPT = """You are parsing a Computer Network Security lab manual PDF.
Your job is to extract the task structure: task IDs, descriptions, and what students are expected to produce.

The text below is extracted from the lab manual, page by page, in order.

Return ONLY a JSON object (no markdown, no explanation) in this exact format:
{{
  "tasks": {{
    "<task_id>": {{
      "description": "<one line description of what the task is>",
      "expected_outputs": ["<what student must show/demonstrate>", ...],
      "text": "<relevant task instructions, condensed>"
    }}
  }}
}}

Task IDs should be normalized like: "1.1A", "1.1B-ICMP", "1.1B-TCP", "1.1B-Subnet", "1.2", "1.3", "1.4"

Lab manual text:
{text}
"""

RUBRIC_PROMPT = """You are a university lab instructor creating a marking rubric for a Computer Network Security lab.

The lab has the following tasks extracted from the lab manual:
{tasks_json}

Allocate marks across all tasks. Base your allocation on:
- Task complexity (more steps / harder concepts = more marks)
- Number of expected outputs required
- Importance to core learning objectives

For each task, also define 2-3 short evaluation criteria that describe what a good submission looks like,
and a 1-2 sentence rationale explaining why this mark weight was chosen.

Return ONLY a JSON object (no markdown, no explanation) in this exact format:
{{
  "rubric": {{
    "<task_id>": {{
      "marks": <number, can be 0.5 increments>,
      "rationale": "<1-2 sentences explaining the mark allocation>",
      "criteria": [
        "<what earns full marks>",
        "<what earns partial marks>",
        "<what earns zero marks>"
      ]
    }}
  }}
}}
"""

STUDENT_SEGMENTATION_PROMPT = """You are processing a student's Computer Network Security lab report PDF.
Your job is to map each piece of content (text and images) to the correct task ID.

Known task IDs from the lab manual:
{task_ids}

The student's PDF content is provided page by page below.
Each page has a page number, extracted text, and a list of image filenames on that page.

Map each page's content to the appropriate task ID. A page may contain content for multiple tasks.
Some pages may be cover pages, introductions, or unrelated content — mark those as "unmatched".

Return ONLY a JSON object (no markdown, no explanation) in this exact format:
{{
  "tasks": {{
    "<task_id>": {{
      "text_chunks": ["<relevant text excerpts for this task>"],
      "image_paths": ["<image filename>", ...]
    }}
  }},
  "unmatched": [
    {{"page_num": <N>, "reason": "<why it doesn't match a task>"}}
  ]
}}

Only include task IDs that actually appear in the student's submission.
For text_chunks, include the student's explanation/observation text, not just headings.

Student PDF content:
{content}
"""


# ── Helpers ───────────────────────────────────────────────────────────────────

def build_text_for_lab(ingested: dict) -> str:
    """Flatten all pages into a single text block for lab manual parsing."""
    parts = []
    for page in ingested["pages"]:
        parts.append(f"--- Page {page['page_num']} ---\n{page['text']}")
    return "\n\n".join(parts)


def build_content_for_student(ingested: dict) -> str:
    """Build a structured text representation of student PDF for segmentation."""
    parts = []
    for page in ingested["pages"]:
        img_names = [Path(img["path"]).name for img in page["images"]]
        img_str = f"  Images on this page: {img_names}" if img_names else "  Images on this page: none"
        parts.append(
            f"--- Page {page['page_num']} ---\n"
            f"{page['text']}\n"
            f"{img_str}"
        )
    return "\n\n".join(parts)


def call_haiku(prompt: str, debug: bool = False) -> str:
    """Call Groq (Llama 3.3 70B) and return the text response."""
    client = Groq()  # reads GROQ_API_KEY from env

    if debug:
        print("\n[DEBUG] Prompt (first 500 chars):")
        print(prompt[:500])
        print("...")

    message = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        max_tokens=4096,
        messages=[{"role": "user", "content": prompt}],
    )

    response_text = message.choices[0].message.content

    if debug:
        usage = message.usage
        print(f"\n[DEBUG] Response ({usage.prompt_tokens} in / {usage.completion_tokens} out tokens):")
        print(response_text[:1000])
        if len(response_text) > 1000:
            print("... (truncated for debug)")

    return response_text


def parse_json_response(raw: str) -> dict:
    """Parse JSON from model response, stripping any accidental markdown fences."""
    clean = raw.strip()
    if clean.startswith("```"):
        lines = clean.split("\n")
        # remove first and last fence lines
        clean = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])
    return json.loads(clean)


# ── Main segmentation functions ───────────────────────────────────────────────

def segment_lab_manual(ingested: dict, debug: bool = False) -> dict:
    print("Segmenting lab manual...")
    text = build_text_for_lab(ingested)
    prompt = LAB_SEGMENTATION_PROMPT.format(text=text)
    raw = call_haiku(prompt, debug=debug)
    parsed = parse_json_response(raw)
    return {
        "source": ingested["source"],
        "type": "lab",
        "tasks": parsed["tasks"],
    }


def assign_orphan_images(ingested: dict, segmented: dict) -> dict:
    """
    Image-only pages (0 chars text) can't be matched by the LLM and land in
    'unmatched'. Assign them to the most recently matched task by page order
    so their images aren't silently dropped from evaluation.
    Cover pages / conclusions (have text but no task match) stay unmatched.
    """
    # Build page_num -> task_id map from segmented tasks
    # We need per-page assignments; segment output doesn't track that directly,
    # so we rebuild from ingested page order and the unmatched list.
    matched_pages = {}  # page_num -> task_id (last task seen up to that page)

    # Walk pages in order, track which task was last assigned
    unmatched_page_nums = {u["page_num"] for u in segmented.get("unmatched", [])}
    image_only_reasons = {"no relevant text", "no text", "image only", "no new information"}

    # Build a rough page->task map: for each page not unmatched, assign to the
    # task whose text_chunks contain text from that page. Since we don't have
    # per-page assignments in the output, we use proximity: walk pages in order,
    # remember the last task that had content, assign orphans to it.
    last_task = None
    updated_tasks = {tid: dict(t) for tid, t in segmented["tasks"].items()}
    still_unmatched = []

    for page in ingested["pages"]:
        pnum = page["page_num"]
        page_text = page["text"].strip()
        page_images = page.get("images", [])

        if pnum not in unmatched_page_nums:
            # Matched page — update last_task by checking which task gained content
            # from this page (heuristic: if page has text, some task owns it)
            if page_text:
                # Find which task has text_chunks matching this page's content
                for tid, tdata in updated_tasks.items():
                    for chunk in tdata.get("text_chunks", []):
                        if chunk and chunk[:30] in page_text or page_text[:30] in chunk:
                            last_task = tid
                            break
            continue

        # Unmatched page — decide what to do
        reason = next((u["reason"] for u in segmented["unmatched"] if u["page_num"] == pnum), "")
        is_image_only = not page_text and page_images

        if is_image_only and last_task:
            # Absorb orphan images into the last matched task
            img_paths = [img["path"] for img in page_images]
            existing = updated_tasks[last_task].get("image_paths", [])
            updated_tasks[last_task]["image_paths"] = existing + [
                p for p in img_paths if p not in existing
            ]
        else:
            still_unmatched.append({"page_num": pnum, "reason": reason})

    return {
        **segmented,
        "tasks": updated_tasks,
        "unmatched": still_unmatched,
    }


def segment_student_pdf(ingested: dict, tasks_json: dict, debug: bool = False) -> dict:
    print(f"Segmenting student PDF: {ingested['source']}")
    task_ids = list(tasks_json["tasks"].keys())
    content = build_content_for_student(ingested)
    prompt = STUDENT_SEGMENTATION_PROMPT.format(
        task_ids=json.dumps(task_ids, indent=2),
        content=content,
    )
    raw = call_haiku(prompt, debug=debug)
    parsed = parse_json_response(raw)
    segmented = {
        "source": ingested["source"],
        "type": "student",
        "tasks": parsed.get("tasks", {}),
        "unmatched": parsed.get("unmatched", []),
    }
    return assign_orphan_images(ingested, segmented)


def generate_rubric(tasks_json: dict, debug: bool = False) -> dict:
    """Ask the LLM to allocate marks across tasks, then normalize to exactly 10."""
    print("Generating rubric...")
    tasks_summary = {
        tid: {
            "description": t["description"],
            "expected_outputs": t["expected_outputs"],
        }
        for tid, t in tasks_json["tasks"].items()
    }
    prompt = RUBRIC_PROMPT.format(tasks_json=json.dumps(tasks_summary, indent=2))
    raw = call_haiku(prompt, debug=debug)
    parsed = parse_json_response(raw)

    # Normalize to exactly 10 marks, rounding to 2 decimal places
    raw_total = sum(v["marks"] for v in parsed["rubric"].values())
    scale = 10.0 / raw_total if raw_total else 1.0
    for entry in parsed["rubric"].values():
        entry["marks"] = round(entry["marks"] * scale, 2)

    # Fix rounding drift on the last task so sum is exactly 10
    total = sum(v["marks"] for v in parsed["rubric"].values())
    drift = round(10.0 - total, 2)
    if drift:
        last_key = list(parsed["rubric"].keys())[-1]
        parsed["rubric"][last_key]["marks"] = round(
            parsed["rubric"][last_key]["marks"] + drift, 2
        )

    parsed["total_marks"] = 10.0
    total = sum(v["marks"] for v in parsed["rubric"].values())
    print(f"  Rubric generated: {len(parsed['rubric'])} tasks, {total} marks total")
    for tid, r in parsed["rubric"].items():
        print(f"    {tid}: {r['marks']} marks — {r.get('rationale', '')[:80]}")
    return parsed


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Segment an ingested PDF JSON into tasks.")
    parser.add_argument("ingested_json", help="Path to <stem>_ingested.json from ingest.py")
    parser.add_argument("--type", choices=["lab", "student"], required=True,
                        help="'lab' to extract task schema, 'student' to map student content to tasks")
    parser.add_argument("--tasks-json", help="Path to lab_segmented.json (required for --type student)")
    parser.add_argument("--generate-rubric", action="store_true",
                        help="After --type lab: generate a 10-mark rubric and save alongside segmented JSON")
    parser.add_argument("--debug", action="store_true", help="Print prompt/response debug info")
    args = parser.parse_args()

    # Load ingested JSON
    ingested_path = Path(args.ingested_json)
    with open(ingested_path) as f:
        ingested = json.load(f)

    if args.type == "lab":
        result = segment_lab_manual(ingested, debug=args.debug)
    else:
        if not args.tasks_json:
            print("Error: --tasks-json is required for --type student", file=sys.stderr)
            sys.exit(1)
        with open(args.tasks_json) as f:
            tasks_json = json.load(f)
        result = segment_student_pdf(ingested, tasks_json, debug=args.debug)

    # Save output
    out_path = ingested_path.parent / ingested_path.name.replace("_ingested.json", "_segmented.json")
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=2)

    if args.type == "lab" and args.generate_rubric:
        rubric = generate_rubric(result, debug=args.debug)
        rubric_path = out_path.parent / "rubric.json"
        with open(rubric_path, "w", encoding="utf-8") as f:
            json.dump(rubric, f, indent=2)
        print(f"Rubric saved: {rubric_path}")

    print(f"\nSegmentation complete.")
    print(f"Tasks found: {list(result['tasks'].keys())}")
    if result.get("unmatched"):
        print(f"Unmatched pages: {[u['page_num'] for u in result['unmatched']]}")
    print(f"Saved: {out_path}")
