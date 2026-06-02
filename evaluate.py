#!/usr/bin/env python3
"""
evaluate.py — Stage 2
Evaluates a segmented student submission against the lab rubric.
Uses two Groq models per task:
  - llama-3.3-70b-versatile  : evaluates code correctness + explanation quality (criteria 1 & 3)
  - meta-llama/llama-4-scout-17b-16e-instruct : evaluates screenshots (criterion 2)

Usage:
    python3 evaluate.py \\
        --student-json  ./pipeline_out/PES1UG23AM203/PES1UG23AM203_segmented.json \\
        --lab-json      ./pipeline_out/lab/lab_manual_segmented.json \\
        --rubric-json   ./pipeline_out/lab/rubric.json \\
        --output-dir    ./pipeline_out/PES1UG23AM203 \\
        [--debug]

Output:
    <output_dir>/<student_stem>_evaluated.json
"""

import argparse
import base64
import json
import sys
import time
from pathlib import Path
from typing import Optional

from groq import Groq

# ── Models ────────────────────────────────────────────────────────────────────

TEXT_MODEL   = "llama-3.3-70b-versatile"
VISION_MODEL = "meta-llama/llama-4-scout-17b-16e-instruct"

# Groq free tier: be conservative, add small delay between calls
CALL_DELAY_SECONDS = 1.5
MAX_IMAGES_PER_TASK = 5  # Groq vision model hard limit

# ── Prompts ───────────────────────────────────────────────────────────────────

TEXT_EVAL_PROMPT = """You are a university lab instructor grading a Computer Network Security lab submission.

TASK: {task_id}
TASK DESCRIPTION: {task_description}
EXPECTED OUTPUTS: {expected_outputs}

RUBRIC FOR THIS TASK (max {max_marks} marks):
{criteria}

STUDENT SUBMISSION TEXT:
{student_text}

Grade this student on TWO criteria based on their text (screenshots are evaluated separately):

1. Procedure correctness — Did the student describe running the correct tool/script and steps for this task?
   (e.g. correct script name, correct target IP, correct protocol — they don't need to paste source code,
   just demonstrate they performed the right procedure)

2. Explanation quality — Did they explain what they observed and why, showing genuine understanding?
   (not just "I ran the script and it worked" — look for described observations, packet details, etc.)

Return ONLY a JSON object (no markdown, no explanation):
{{
  "procedure_correct": {{
    "score": <0.0 to 1.0, where 1.0 = correct procedure clearly described, 0.5 = partially correct or vague, 0.0 = wrong or missing>,
    "reason": "<one sentence>"
  }},
  "explanation_quality": {{
    "score": <0.0 to 1.0>,
    "reason": "<one sentence>"
  }},
  "text_notes": "<any overall notes about the text submission>"
}}

Be strict but fair. A score of 1.0 requires genuine understanding, not just copy-paste.
If the student has no submission text for this task, score both as 0.0.
"""

VISION_EVAL_PROMPT = """You are a university lab instructor grading a Computer Network Security lab submission.

TASK: {task_id}
TASK DESCRIPTION: {task_description}
EXPECTED OUTPUTS (what correct screenshots should show): {expected_outputs}

Look at the student's screenshot(s) attached.

Grade criterion 2 only:
2. Screenshot validity — Does the screenshot show the expected output for this task?
   (e.g. correct Wireshark capture, correct terminal output, correct packets visible)

Return ONLY a JSON object (no markdown, no explanation):
{{
  "screenshot_valid": {{
    "score": <0.0 to 1.0, where 1.0 = screenshot clearly shows expected output, 0.5 = partially shows it, 0.0 = wrong/missing>,
    "reason": "<one sentence describing what you see in the screenshot and whether it matches expectations>"
  }},
  "screenshots_found": <number of screenshots you can see>,
  "vision_notes": "<any observations about image quality or content>"
}}

If no screenshot is provided, return score 0.0 with reason "No screenshot provided".
"""

NO_SCREENSHOT_RESULT = {
    "screenshot_valid": {
        "score": 0.0,
        "reason": "No screenshots found for this task"
    },
    "screenshots_found": 0,
    "vision_notes": "Task had no images in segmented output"
}

# ── Groq helpers ──────────────────────────────────────────────────────────────

def load_image_as_b64(image_path: str) -> Optional[str]:
    """Load an image file and return base64 encoded string."""
    path = Path(image_path)
    if not path.exists():
        print(f"  [warn] image not found: {image_path}", file=sys.stderr)
        return None
    with open(path, "rb") as f:
        return base64.standard_b64encode(f.read()).decode("utf-8")


def call_text_model(client: Groq, prompt: str, debug: bool = False) -> str:
    """Call Groq text model."""
    if debug:
        print(f"\n  [DEBUG text] prompt length: {len(prompt)} chars")

    response = client.chat.completions.create(
        model=TEXT_MODEL,
        max_tokens=1024,
        temperature=0.1,  # low temp for consistent grading
        messages=[{"role": "user", "content": prompt}],
    )
    text = response.choices[0].message.content

    if debug:
        usage = response.usage
        print(f"  [DEBUG text] {usage.prompt_tokens} in / {usage.completion_tokens} out tokens")
        print(f"  [DEBUG text] response: {text[:300]}")

    return text


def call_vision_model(client: Groq, prompt: str, image_paths: list[str], debug: bool = False) -> str:
    """Call Groq vision model with one or more images."""
    content = []

    # Add images up to model limit, prefer first (most likely to be relevant)
    loaded = 0
    for img_path in image_paths[:MAX_IMAGES_PER_TASK]:
        b64 = load_image_as_b64(img_path)
        if b64:
            content.append({
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{b64}"}
            })
            loaded += 1

    if not content:
        # No images loaded — return a canned no-screenshot result
        return json.dumps(NO_SCREENSHOT_RESULT)

    # Add text prompt after images
    content.append({"type": "text", "text": prompt})

    if debug:
        print(f"\n  [DEBUG vision] sending {loaded} image(s)")

    response = client.chat.completions.create(
        model=VISION_MODEL,
        max_tokens=1024,
        temperature=0.1,
        messages=[{"role": "user", "content": content}],
    )
    text = response.choices[0].message.content

    if debug:
        usage = response.usage
        print(f"  [DEBUG vision] {usage.prompt_tokens} in / {usage.completion_tokens} out tokens")
        print(f"  [DEBUG vision] response: {text[:300]}")

    return text


def parse_json_response(raw: str) -> dict:
    """Parse JSON from model response, stripping accidental markdown fences."""
    clean = raw.strip()
    if clean.startswith("```"):
        lines = clean.split("\n")
        clean = "\n".join(lines[1:-1] if lines[-1].strip() == "```" else lines[1:])
    return json.loads(clean)


# ── Per-task evaluation ───────────────────────────────────────────────────────

def evaluate_task(
    client: Groq,
    task_id: str,
    student_task: dict,
    lab_task: dict,
    rubric_entry: dict,
    debug: bool = False,
) -> dict:
    """
    Evaluate a single task for one student.
    Returns a result dict with scores for all three criteria + final mark.
    """
    print(f"  Evaluating task {task_id}...", end=" ", flush=True)

    max_marks = rubric_entry["marks"]
    criteria   = rubric_entry["criteria"]
    description = lab_task.get("description", "")
    expected    = lab_task.get("expected_outputs", [])

    # Combine student text chunks
    text_chunks = student_task.get("text_chunks", [])
    student_text = "\n\n".join(text_chunks) if text_chunks else "(no text submitted for this task)"

    # Resolve image paths — segmented JSON may store filenames or full paths
    raw_image_paths = student_task.get("image_paths", [])

    # ── Text evaluation (criteria 1 + 3) ──
    text_prompt = TEXT_EVAL_PROMPT.format(
        task_id=task_id,
        task_description=description,
        expected_outputs=json.dumps(expected),
        max_marks=max_marks,
        criteria="\n".join(f"- {c}" for c in criteria),
        student_text=student_text,
    )

    try:
        text_raw = call_text_model(client, text_prompt, debug=debug)
        time.sleep(CALL_DELAY_SECONDS)
        text_result = parse_json_response(text_raw)
    except Exception as e:
        print(f"\n  [error] text eval failed for {task_id}: {e}", file=sys.stderr)
        text_result = {
            "procedure_correct": {"score": 0.0, "reason": f"Eval error: {e}"},
            "explanation_quality": {"score": 0.0, "reason": f"Eval error: {e}"},
            "text_notes": "Evaluation failed"
        }

    # ── Vision evaluation (criterion 2) ──
    if raw_image_paths:
        vision_prompt = VISION_EVAL_PROMPT.format(
            task_id=task_id,
            task_description=description,
            expected_outputs=json.dumps(expected),
        )
        try:
            vision_raw = call_vision_model(client, vision_prompt, raw_image_paths, debug=debug)
            time.sleep(CALL_DELAY_SECONDS)
            vision_result = parse_json_response(vision_raw)
        except Exception as e:
            print(f"\n  [error] vision eval failed for {task_id}: {e}", file=sys.stderr)
            vision_result = {
                "screenshot_valid": {"score": 0.0, "reason": f"Eval error: {e}"},
                "screenshots_found": 0,
                "vision_notes": "Evaluation failed"
            }
    else:
        vision_result = NO_SCREENSHOT_RESULT

    # ── Compute final mark ──
    # Weighted: screenshot 40%, procedure 30%, explanation 30%
    # Fall back to "code_correct" in case LLM returns the old key name
    proc = text_result.get("procedure_correct") or text_result.get("code_correct") or {}
    c1 = proc.get("score", 0.0)
    if not text_result.get("procedure_correct") and debug:
        print(f"  [warn] procedure_correct missing from text_result keys: {list(text_result.keys())}")
    c2 = vision_result.get("screenshot_valid", {}).get("score", 0.0)
    c3 = text_result.get("explanation_quality", {}).get("score", 0.0)

    awarded = round(max_marks * (0.30 * c1 + 0.40 * c2 + 0.30 * c3), 2)

    result = {
        "task_id": task_id,
        "max_marks": max_marks,
        "awarded_marks": awarded,
        "criteria_scores": {
            "procedure_correct":   {"score": c1, "reason": proc.get("reason", "")},
            "screenshot_valid":    {"score": c2, "reason": vision_result.get("screenshot_valid", {}).get("reason", "")},
            "explanation_quality": {"score": c3, "reason": text_result.get("explanation_quality", {}).get("reason", "")},
        },
        "feedback": {
            "text_notes":   text_result.get("text_notes", ""),
            "vision_notes": vision_result.get("vision_notes", ""),
        },
        "meta": {
            "images_evaluated": vision_result.get("screenshots_found", 0),
            "text_length": len(student_text),
            "task_submitted": bool(text_chunks or raw_image_paths),
        }
    }

    print(f"{awarded}/{max_marks} marks  (procedure={c1:.1f} screenshot={c2:.1f} explanation={c3:.1f})")
    return result


# ── Main evaluation ───────────────────────────────────────────────────────────

def evaluate_student(
    student_json: Path,
    lab_json: Path,
    rubric_json: Path,
    output_dir: Path,
    debug: bool = False,
) -> dict:
    with open(student_json, encoding="utf-8") as f:
        student = json.load(f)
    with open(lab_json, encoding="utf-8") as f:
        lab = json.load(f)
    with open(rubric_json, encoding="utf-8") as f:
        rubric = json.load(f)

    client = Groq()  # reads GROQ_API_KEY from env
    source = student["source"]
    print(f"\nEvaluating: {source}")
    print(f"Tasks in rubric: {list(rubric['rubric'].keys())}")
    print(f"Tasks submitted: {list(student['tasks'].keys())}\n")

    # Base dir for resolving bare image filenames stored by the LLM segmenter
    img_base_dir = student_json.parent

    task_results = []
    total_awarded = 0.0
    total_max     = 0.0

    for task_id, rubric_entry in rubric["rubric"].items():
        max_marks = rubric_entry["marks"]
        total_max = round(total_max + max_marks, 2)

        student_task = student["tasks"].get(task_id)

        if not student_task:
            # Task not submitted
            print(f"  Task {task_id}: NOT SUBMITTED (0/{max_marks})")
            task_results.append({
                "task_id": task_id,
                "max_marks": max_marks,
                "awarded_marks": 0.0,
                "criteria_scores": {
                    "procedure_correct":   {"score": 0.0, "reason": "Task not submitted"},
                    "screenshot_valid":    {"score": 0.0, "reason": "Task not submitted"},
                    "explanation_quality": {"score": 0.0, "reason": "Task not submitted"},
                },
                "feedback": {"text_notes": "Task not found in submission", "vision_notes": ""},
                "meta": {"images_evaluated": 0, "text_length": 0, "task_submitted": False},
            })
            continue

        # Resolve image paths: bare filenames -> full paths relative to student JSON dir
        raw_paths = student_task.get("image_paths", [])
        resolved_paths = []
        for p in raw_paths:
            fp = Path(p)
            resolved_paths.append(str(fp if fp.is_absolute() or fp.exists() else img_base_dir / fp.name))
        student_task = {**student_task, "image_paths": resolved_paths}

        lab_task = lab["tasks"].get(task_id, {})
        result = evaluate_task(client, task_id, student_task, lab_task, rubric_entry, debug=debug)
        task_results.append(result)
        total_awarded = round(total_awarded + result["awarded_marks"], 2)

    # Build final report
    report = {
        "source": source,
        "total_marks": {
            "awarded": total_awarded,
            "max": total_max,
            "percentage": round(100 * total_awarded / total_max, 1) if total_max else 0.0,
        },
        "tasks": task_results,
        "unmatched_pages": student.get("unmatched", []),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(source).stem
    out_path = output_dir / f"{stem}_evaluated.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    print(f"\nFinal score: {total_awarded}/{total_max} ({report['total_marks']['percentage']}%)")
    print(f"Saved: {out_path}")
    return report, out_path


# ── Entry point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluate a segmented student submission.")
    parser.add_argument("--student-json", required=True,
                        help="Path to student _segmented.json")
    parser.add_argument("--lab-json", required=True,
                        help="Path to lab manual _segmented.json")
    parser.add_argument("--rubric-json", required=True,
                        help="Path to rubric.json")
    parser.add_argument("--output-dir", required=True,
                        help="Directory to write _evaluated.json")
    parser.add_argument("--debug", action="store_true",
                        help="Print model prompt/response debug info")
    args = parser.parse_args()

    evaluate_student(
        student_json=Path(args.student_json),
        lab_json=Path(args.lab_json),
        rubric_json=Path(args.rubric_json),
        output_dir=Path(args.output_dir),
        debug=args.debug,
    )
