#!/usr/bin/env python3
"""
test_pipeline.py — Pipeline verification tool
Runs ingest (+ optional segment) on a folder of student PDFs,
then generates an HTML report to visually verify extractions.

Usage:
    # Ingest only (no API key needed):
    python3 test_pipeline.py ./student_pdfs --output-dir ./pipeline_out --no-segment

    # Full pipeline with segmentation:
    python3 test_pipeline.py ./student_pdfs --output-dir ./pipeline_out \
        --lab-manual ./lab_manual.pdf

    # If lab already segmented:
    python3 test_pipeline.py ./student_pdfs --output-dir ./pipeline_out \
        --tasks-json ./pipeline_out/lab/lab_manual_segmented.json

The HTML report is saved to ./pipeline_out/review.html — open in any browser.
Images are embedded as base64 so the report is fully self-contained.
"""

import argparse
import base64
import json
import os
import subprocess
import sys
import time
from pathlib import Path

# ── Helpers ───────────────────────────────────────────────────────────────────

def run_ingest(pdf_path: Path, output_dir: Path) -> Path:
    """Run ingest.py on a single PDF. Returns path to ingested JSON."""
    result = subprocess.run(
        [sys.executable, str(Path(__file__).parent / "ingest.py"),
         str(pdf_path), "--output-dir", str(output_dir)],
        capture_output=True, text=True
    )
    if result.returncode != 0:
        raise RuntimeError(f"ingest.py failed for {pdf_path.name}:\n{result.stderr}")
    print(result.stdout.strip())

    json_path = output_dir / f"{pdf_path.stem}_ingested.json"
    if not json_path.exists():
        raise FileNotFoundError(f"Expected ingested JSON not found: {json_path}")
    return json_path


def run_segment(ingested_json: Path, doc_type: str, tasks_json: Path = None, generate_rubric: bool = False) -> Path:
    """Run segment.py on an ingested JSON. Returns path to segmented JSON."""
    cmd = [sys.executable, str(Path(__file__).parent / "segment.py"),
           str(ingested_json), "--type", doc_type]
    if tasks_json:
        cmd += ["--tasks-json", str(tasks_json)]
    if generate_rubric:
        cmd += ["--generate-rubric"]

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"segment.py failed:\n{result.stderr}\n{result.stdout}")
    print(result.stdout.strip())

    out_path = ingested_json.parent / ingested_json.name.replace("_ingested.json", "_segmented.json")
    if not out_path.exists():
        raise FileNotFoundError(f"Expected segmented JSON not found: {out_path}")
    return out_path


def run_evaluate(student_seg_json: Path, lab_seg_json: Path, rubric_json: Path, output_dir: Path) -> Path:
    """Run evaluate.py on a segmented student JSON. Returns path to evaluated JSON."""
    cmd = [sys.executable, str(Path(__file__).parent / "evaluate.py"),
           "--student-json", str(student_seg_json),
           "--lab-json",     str(lab_seg_json),
           "--rubric-json",  str(rubric_json),
           "--output-dir",   str(output_dir)]

    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(f"evaluate.py failed:\n{result.stderr}\n{result.stdout}")
    print(result.stdout.strip())

    stem = student_seg_json.name.replace("_segmented.json", "")
    out_path = output_dir / f"{stem}_evaluated.json"
    if not out_path.exists():
        raise FileNotFoundError(f"Expected evaluated JSON not found: {out_path}")
    return out_path


def img_to_b64(img_path: str) -> str:
    """Read an image file and return a base64 data URI."""
    with open(img_path, "rb") as f:
        data = base64.b64encode(f.read()).decode()
    return f"data:image/png;base64,{data}"


def load_json(path: Path) -> dict:
    with open(path) as f:
        return json.load(f)


# ── HTML generation ───────────────────────────────────────────────────────────

HTML_HEAD = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Pipeline Extraction Review</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  body { font-family: system-ui, sans-serif; background: #0f1117; color: #e0e0e0; }

  .header {
    padding: 24px 32px;
    background: #1a1d27;
    border-bottom: 1px solid #2d3044;
    display: flex; align-items: center; gap: 16px;
  }
  .header h1 { font-size: 1.4rem; font-weight: 600; color: #fff; }
  .header .meta { font-size: 0.85rem; color: #888; margin-left: auto; }

  .student-block {
    margin: 24px 32px;
    background: #1a1d27;
    border: 1px solid #2d3044;
    border-radius: 10px;
    overflow: hidden;
  }

  .student-header {
    padding: 16px 20px;
    background: #1f2235;
    border-bottom: 1px solid #2d3044;
    display: flex; align-items: center; gap: 12px; cursor: pointer;
    user-select: none;
  }
  .student-header:hover { background: #252840; }
  .student-header h2 { font-size: 1rem; font-weight: 600; color: #a0aaff; }
  .student-header .stats { font-size: 0.8rem; color: #888; margin-left: auto; }
  .toggle-icon { font-size: 1rem; color: #666; transition: transform 0.2s; }
  .collapsed .toggle-icon { transform: rotate(-90deg); }

  .student-body { padding: 0; }

  /* Page strip */
  .pages-strip {
    display: flex; gap: 8px; padding: 12px 20px;
    overflow-x: auto; background: #161825;
    border-bottom: 1px solid #2d3044;
  }
  .page-chip {
    flex-shrink: 0; padding: 4px 10px; border-radius: 20px;
    font-size: 0.75rem; cursor: pointer;
    background: #2a2d42; color: #aaa; border: 1px solid #3a3d52;
    transition: all 0.15s;
  }
  .page-chip:hover { background: #3a3d52; color: #fff; }
  .page-chip.has-images { border-color: #5566ff; color: #8899ff; }
  .page-chip.active { background: #5566ff; color: #fff; border-color: #5566ff; }

  /* Page detail */
  .page-detail { display: none; padding: 20px; }
  .page-detail.visible { display: flex; gap: 20px; flex-wrap: wrap; }

  .page-text {
    flex: 1; min-width: 280px; max-width: 520px;
    background: #161825; border: 1px solid #2d3044;
    border-radius: 6px; padding: 14px;
    font-family: monospace; font-size: 0.78rem; color: #ccc;
    white-space: pre-wrap; word-break: break-word;
    max-height: 400px; overflow-y: auto;
  }
  .page-text-label { font-size: 0.7rem; color: #666; margin-bottom: 6px; }

  .page-images { flex: 2; min-width: 300px; }
  .page-images-label { font-size: 0.7rem; color: #666; margin-bottom: 8px; }
  .images-grid { display: flex; flex-wrap: wrap; gap: 10px; }

  .img-card {
    background: #161825; border: 1px solid #2d3044;
    border-radius: 6px; overflow: hidden; max-width: 420px;
  }
  .img-card.flagged { border-color: #ff8833; }
  .img-card img { display: block; width: 100%; height: auto; max-height: 300px; object-fit: contain; }
  .img-meta {
    padding: 6px 10px; font-size: 0.7rem; color: #888;
    display: flex; gap: 8px; align-items: center; flex-wrap: wrap;
  }
  .flag-badge {
    background: #ff8833; color: #000; border-radius: 4px;
    padding: 1px 6px; font-size: 0.65rem; font-weight: 600;
  }
  .no-images { color: #555; font-size: 0.8rem; font-style: italic; padding: 8px 0; }

  /* Segmentation section */
  .seg-section {
    margin: 0 20px 20px 20px;
    border: 1px solid #2d3044; border-radius: 8px; overflow: hidden;
  }
  .seg-header {
    padding: 10px 16px; background: #1a1e30;
    font-size: 0.8rem; font-weight: 600; color: #7788cc;
    border-bottom: 1px solid #2d3044;
  }
  .task-grid { display: flex; flex-direction: column; gap: 0; }
  .task-row {
    padding: 12px 16px; border-bottom: 1px solid #1e2133;
    display: flex; gap: 16px; align-items: flex-start;
  }
  .task-row:last-child { border-bottom: none; }
  .task-id {
    flex-shrink: 0; width: 110px;
    font-weight: 700; font-size: 0.85rem; color: #a0aaff;
  }
  .task-content { flex: 1; }
  .task-text {
    font-size: 0.78rem; color: #bbb; font-family: monospace;
    white-space: pre-wrap; word-break: break-word;
    max-height: 120px; overflow-y: auto;
    background: #111320; padding: 8px; border-radius: 4px; margin-bottom: 8px;
  }
  .task-images { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 6px; }
  .task-img { max-width: 300px; border-radius: 4px; border: 1px solid #3a3d52; }
  .task-img.flagged { border-color: #ff8833; }
  .unmatched-section {
    padding: 10px 16px; font-size: 0.78rem; color: #888;
    background: #13151f;
  }
  .unmatched-item { margin: 2px 0; }

  /* Summary table */
  .summary {
    margin: 24px 32px;
    background: #1a1d27; border: 1px solid #2d3044;
    border-radius: 10px; overflow: hidden;
  }
  .summary h2 {
    padding: 14px 20px; font-size: 0.95rem;
    background: #1f2235; border-bottom: 1px solid #2d3044; color: #fff;
  }
  table { width: 100%; border-collapse: collapse; font-size: 0.82rem; }
  th { padding: 10px 16px; text-align: left; color: #888; font-weight: 500;
       background: #161825; border-bottom: 1px solid #2d3044; }
  td { padding: 10px 16px; border-bottom: 1px solid #1a1d27; color: #ccc; }
  tr:last-child td { border-bottom: none; }
  tr:hover td { background: #1f2235; }
  .ok { color: #44cc88; } .warn { color: #ff8833; } .err { color: #ff4455; }

  /* Evaluation section */
  .eval-section {
    margin: 0 20px 20px 20px;
    border: 1px solid #2d3044; border-radius: 8px; overflow: hidden;
  }
  .eval-header {
    padding: 10px 16px; background: #1a2030;
    font-size: 0.8rem; font-weight: 600; color: #66aaff;
    border-bottom: 1px solid #2d3044;
    display: flex; align-items: center; gap: 12px;
  }
  .total-score {
    margin-left: auto; font-size: 1rem; font-weight: 700; color: #fff;
  }
  .eval-task-row {
    padding: 12px 16px; border-bottom: 1px solid #1e2133;
    display: grid; grid-template-columns: 100px 1fr 1fr 1fr 100px;
    gap: 12px; align-items: start; font-size: 0.8rem;
  }
  .eval-task-row:last-child { border-bottom: none; }
  .eval-task-id { font-weight: 700; color: #a0aaff; }
  .criterion { padding: 6px 8px; border-radius: 4px; background: #111320; }
  .criterion-label { font-size: 0.65rem; color: #666; margin-bottom: 2px; }
  .criterion-score { font-weight: 600; margin-bottom: 2px; }
  .criterion-reason { font-size: 0.72rem; color: #999; }
  .task-feedback { font-size: 0.72rem; color: #778; font-style: italic; padding: 4px 8px 8px 8px; }

  /* Scoring detail */
  .score-detail { margin: 0 20px 16px; border: 1px solid #2a2d42; border-radius: 6px; overflow: hidden; }
  .score-detail-header {
    padding: 8px 14px; background: #151728; font-size: 0.75rem; font-weight: 600;
    color: #6677bb; cursor: pointer; user-select: none; display: flex; align-items: center; gap: 8px;
  }
  .score-detail-header:hover { background: #1a1e30; }
  .score-detail-body { display: none; }
  .score-detail-body.open { display: block; }
  .score-task-block { border-top: 1px solid #2a2d42; padding: 12px 14px; }
  .score-task-title { font-size: 0.78rem; font-weight: 600; color: #a0aaff; margin-bottom: 6px; }
  .score-formula { font-size: 0.72rem; color: #aaa; font-family: monospace; margin-bottom: 8px; }
  .score-lab-context {
    font-size: 0.7rem; color: #7a8aaa; background: #0d1020; border-left: 2px solid #444a7a;
    padding: 5px 8px; margin-bottom: 6px; line-height: 1.5;
  }
  .score-label { font-weight: 600; color: #8890bb; }
  .score-chunks { margin-top: 6px; }
  .score-chunk {
    font-size: 0.7rem; color: #888; background: #0f1117; border-left: 2px solid #3a3d52;
    padding: 4px 8px; margin-bottom: 4px; white-space: pre-wrap; word-break: break-word; max-height: 100px;
    overflow-y: auto;
  }
  .score-meta { font-size: 0.68rem; color: #556; margin-top: 4px; }
  .score-high { color: #44cc88; }
  .score-mid  { color: #ff8833; }
  .score-low  { color: #ff4455; }
  .task-mark { font-weight: 700; font-size: 0.95rem; text-align: right; }
  .not-submitted { color: #555; font-style: italic; font-size: 0.78rem; }
</style>
</head>
<body>
"""

HTML_SCRIPTS = """
<script>
function toggleStudent(id) {
  const block = document.getElementById('student-' + id);
  block.classList.toggle('collapsed');
  const body = block.querySelector('.student-body');
  body.style.display = block.classList.contains('collapsed') ? 'none' : 'block';
}

function toggleDetail(id) {
  const body = document.getElementById(id);
  const hdr  = body.previousElementSibling;
  const open = body.classList.toggle('open');
  hdr.textContent = (open ? '▼' : '▶') + ' Scoring detail — text assigned per task & similarity scores';
}

function showPage(studentId, pageNum) {
  // hide all page details for this student
  document.querySelectorAll('#student-' + studentId + ' .page-detail').forEach(el => {
    el.classList.remove('visible');
  });
  // deactivate all chips
  document.querySelectorAll('#student-' + studentId + ' .page-chip').forEach(el => {
    el.classList.remove('active');
  });
  // show selected
  const detail = document.getElementById('detail-' + studentId + '-' + pageNum);
  if (detail) detail.classList.add('visible');
  const chip = document.getElementById('chip-' + studentId + '-' + pageNum);
  if (chip) chip.classList.add('active');
}
</script>
"""

def build_student_html(student_id: str, idx: int, ingested: dict, segmented: dict = None, evaluated: dict = None, lab_tasks: dict = None) -> str:
    pages = ingested["pages"]
    total_imgs = ingested["total_images"]
    total_flagged = ingested.get("total_flagged_images", 0)
    source = ingested["source"]

    stats_str = f"{len(pages)} pages · {total_imgs} images"
    if total_flagged:
        stats_str += f" · {total_flagged} flagged"
    if segmented:
        n_tasks = len(segmented.get("tasks", {}))
        n_unmatched = len(segmented.get("unmatched", []))
        stats_str += f" · {n_tasks} tasks mapped"
        if n_unmatched:
            stats_str += f" · {n_unmatched} unmatched"
    if evaluated:
        tm = evaluated["total_marks"]
        stats_str += f" · SCORE: {tm['awarded']}/{tm['max']} ({tm['percentage']}%)"

    html = f"""
<div class="student-block" id="student-{idx}">
  <div class="student-header" onclick="toggleStudent({idx})">
    <span class="toggle-icon">▼</span>
    <h2>{source}</h2>
    <span class="stats">{stats_str}</span>
  </div>
  <div class="student-body">
"""

    # Page chips strip
    html += '<div class="pages-strip">'
    for page in pages:
        pn = page["page_num"]
        has_imgs = len(page["images"]) > 0
        chip_cls = "page-chip has-images" if has_imgs else "page-chip"
        html += f'<span class="{chip_cls}" id="chip-{idx}-{pn}" onclick="showPage({idx}, {pn})">p{pn}'
        if has_imgs:
            html += f' [{len(page["images"])}]'
        html += '</span>'
    html += '</div>'

    # Page details (hidden until chip clicked)
    for page in pages:
        pn = page["page_num"]
        text = page["text"] or "(no text extracted)"

        html += f'<div class="page-detail" id="detail-{idx}-{pn}">'

        # Text column
        html += f'<div class="page-text"><div class="page-text-label">PAGE {pn} TEXT</div>{text}</div>'

        # Images column
        html += '<div class="page-images"><div class="page-images-label">EXTRACTED IMAGES</div>'
        if page["images"]:
            html += '<div class="images-grid">'
            for img in page["images"]:
                flagged = img.get("possibly_decorative", False)
                card_cls = "img-card flagged" if flagged else "img-card"
                try:
                    b64 = img_to_b64(img["path"])
                    html += f'<div class="{card_cls}">'
                    html += f'<img src="{b64}" alt="{Path(img["path"]).name}">'
                    html += f'<div class="img-meta">'
                    html += f'<span>{Path(img["path"]).name}</span>'
                    html += f'<span>{img["width"]}×{img["height"]}</span>'
                    html += f'<span>{img["size_bytes"] // 1024}KB</span>'
                    if flagged:
                        html += '<span class="flag-badge">possibly decorative</span>'
                    html += '</div></div>'
                except Exception as e:
                    html += f'<div class="img-card"><div class="img-meta">⚠ Could not load: {e}</div></div>'
            html += '</div>'
        else:
            html += '<div class="no-images">No images on this page</div>'
        html += '</div>'  # page-images

        html += '</div>'  # page-detail

    # Segmentation results
    if segmented and segmented.get("tasks"):
        html += '<div class="seg-section">'
        html += '<div class="seg-header">SEGMENTATION — Task Mapping</div>'
        html += '<div class="task-grid">'

        # Build a quick lookup: image path → image metadata
        all_images = {img["path"]: img for page in pages for img in page["images"]}

        for task_id, task_data in segmented["tasks"].items():
            html += f'<div class="task-row">'
            html += f'<div class="task-id">{task_id}</div>'
            html += '<div class="task-content">'

            chunks = task_data.get("text_chunks", [])
            if chunks:
                combined = "\n---\n".join(chunks)
                html += f'<div class="task-text">{combined}</div>'

            img_paths = task_data.get("image_paths", [])
            if img_paths:
                html += '<div class="task-images">'
                for img_name in img_paths:
                    # img_name may be just filename or full path — resolve it
                    matched_path = None
                    for full_path in all_images:
                        if Path(full_path).name == img_name or full_path == img_name:
                            matched_path = full_path
                            break

                    if matched_path:
                        flagged = all_images[matched_path].get("possibly_decorative", False)
                        img_cls = "task-img flagged" if flagged else "task-img"
                        try:
                            b64 = img_to_b64(matched_path)
                            html += f'<img class="{img_cls}" src="{b64}" title="{img_name}">'
                        except Exception as e:
                            html += f'<span style="color:#f84">⚠ {img_name}: {e}</span>'
                    else:
                        html += f'<span style="color:#f84; font-size:0.75rem">⚠ image not found: {img_name}</span>'
                html += '</div>'

            html += '</div></div>'  # task-content, task-row

        html += '</div>'  # task-grid

        unmatched = segmented.get("unmatched", [])
        if unmatched:
            html += '<div class="unmatched-section"><strong>Unmatched pages:</strong> '
            for u in unmatched:
                html += f'<span class="unmatched-item">p{u["page_num"]} ({u.get("reason","?")})</span>  '
            html += '</div>'

        html += '</div>'  # seg-section

    # ── Evaluation results ──
    if evaluated and evaluated.get("tasks"):
        tm = evaluated["total_marks"]
        pct_cls = "score-high" if tm["percentage"] >= 70 else ("score-mid" if tm["percentage"] >= 40 else "score-low")
        html += '<div class="eval-section">'
        html += f'<div class="eval-header">EVALUATION RESULTS'
        html += f'<span class="total-score {pct_cls}">{tm["awarded"]}/{tm["max"]} ({tm["percentage"]}%)</span></div>'

        for task in evaluated["tasks"]:
            tid = task["task_id"]
            submitted = task["meta"].get("task_submitted", True)
            awarded = task["awarded_marks"]
            max_m   = task["max_marks"]
            mark_cls = "score-high" if awarded >= max_m * 0.7 else ("score-mid" if awarded >= max_m * 0.4 else "score-low")

            html += f'<div class="eval-task-row">'
            html += f'<div class="eval-task-id">{tid}</div>'

            if not submitted:
                html += f'<div class="not-submitted" style="grid-column:2/5">Not submitted</div>'
            else:
                for key, label in [
                    ("procedure_correct", "Procedure"),
                    ("screenshot_valid", "Screenshot"),
                    ("explanation_quality", "Explanation"),
                ]:
                    cs = task["criteria_scores"].get(key, {})
                    score = cs.get("score", 0.0)
                    reason = cs.get("reason", "")
                    s_cls = "score-high" if score >= 0.7 else ("score-mid" if score >= 0.4 else "score-low")
                    html += f'<div class="criterion">'
                    html += f'<div class="criterion-label">{label}</div>'
                    html += f'<div class="criterion-score {s_cls}">{score:.1f}/1.0</div>'
                    html += f'<div class="criterion-reason">{reason}</div>'
                    html += '</div>'

            html += f'<div class="task-mark {mark_cls}">{awarded}/{max_m}</div>'
            html += '</div>'  # eval-task-row

            # Overall feedback notes
            fb = task.get("feedback", {})
            notes = " | ".join(filter(None, [fb.get("text_notes",""), fb.get("vision_notes","")]))
            if notes and submitted:
                html += f'<div class="task-feedback">{notes}</div>'

        html += '</div>'  # eval-section

    # ── Scoring detail: text chunks + similarity scores per task ──
    if segmented and evaluated and segmented.get("tasks"):
        detail_id = f"sd_{idx}"
        html += f'<div class="score-detail">'
        html += f'<div class="score-detail-header" onclick="toggleDetail(\'{detail_id}\')">'
        html += f'▶ Scoring detail — text assigned per task &amp; similarity scores</div>'
        html += f'<div class="score-detail-body" id="{detail_id}">'

        for task in evaluated["tasks"]:
            tid   = task["task_id"]
            max_m = task["max_marks"]
            seg_task  = segmented["tasks"].get(tid, {}) if segmented else {}
            lab_task  = (lab_tasks or {}).get(tid, {})
            proc  = seg_task.get("procedure_score", "n/a")
            expl  = seg_task.get("explanation_score", "n/a")
            chunks = seg_task.get("text_chunks", [])
            n_imgs = len(seg_task.get("image_paths", []))
            awarded = task["awarded_marks"]
            screenshot_score = task.get("criteria_scores", {}).get("screenshot_valid", {}).get("score", "n/a")
            screenshot_reason = task.get("criteria_scores", {}).get("screenshot_valid", {}).get("reason", "")

            html += f'<div class="score-task-block">'
            html += f'<div class="score-task-title">{tid} — {awarded}/{max_m} marks</div>'

            if isinstance(proc, float):
                ss = screenshot_score if isinstance(screenshot_score, float) else 0.0
                html += (f'<div class="score-formula">'
                         f'{max_m} &times; (0.35 &times; proc&nbsp;<b>{proc:.3f}</b>'
                         f' + 0.35 &times; expl&nbsp;<b>{expl:.3f}</b>'
                         f' + 0.30 &times; screenshot&nbsp;<b>{ss:.3f}</b>)'
                         f' = <b>{awarded}</b>'
                         f'</div>')

            # Lab context: what was the similarity compared against?
            if lab_task:
                lab_desc = lab_task.get("description", "")
                lab_out  = lab_task.get("expected_outputs", [])
                safe_desc = str(lab_desc).replace('<','&lt;').replace('>','&gt;')
                html += f'<div class="score-lab-context">'
                html += f'<span class="score-label">Lab description (procedure similarity target):</span> {safe_desc}<br>'
                if lab_out:
                    safe_out = '; '.join(str(o).replace('<','&lt;').replace('>','&gt;') for o in lab_out[:3])
                    html += f'<span class="score-label">Expected outputs (explanation similarity target):</span> {safe_out}'
                html += '</div>'

            # Student text assigned to this task
            if chunks:
                html += '<div class="score-chunks">'
                html += '<div class="score-label">Student text assigned to this task:</div>'
                for chunk in chunks:
                    safe = chunk[:400].replace('<','&lt;').replace('>','&gt;')
                    html += f'<div class="score-chunk">{safe}</div>'
                html += '</div>'
            else:
                html += '<div class="score-meta">No text chunks assigned to this task</div>'

            html += f'<div class="score-meta">{n_imgs} image(s) assigned'
            if screenshot_reason:
                safe_r = str(screenshot_reason).replace('<','&lt;').replace('>','&gt;')
                html += f' &mdash; screenshot: {safe_r}'
            html += '</div>'
            html += '</div>'  # score-task-block

        html += '</div></div>'  # score-detail-body, score-detail

    html += '</div></div>'  # student-body, student-block
    return html


def build_summary_html(results: list) -> str:
    has_scores = any(r.get("evaluated") for r in results)
    html = '<div class="summary"><h2>Summary</h2><table>'
    headers = ['File', 'Pages', 'Images', 'Flagged', 'Tasks Mapped', 'Unmatched']
    if has_scores:
        headers += ['Score', 'Pct']
    headers += ['Status']
    html += '<tr>' + ''.join(f'<th>{h}</th>' for h in headers) + '</tr>'

    for r in results:
        ing = r["ingested"]
        seg = r.get("segmented")
        ev  = r.get("evaluated")
        flagged    = ing.get("total_flagged_images", 0)
        n_tasks    = len(seg["tasks"]) if seg else "—"
        n_unmatched = len(seg.get("unmatched", [])) if seg else "—"
        status     = '<span class="ok">OK</span>' if not r.get("error") else f'<span class="err">ERR: {r["error"]}</span>'
        warn_flag  = f'<span class="warn">{flagged}</span>' if flagged else str(flagged)

        html += f'<tr><td>{ing["source"]}</td><td>{ing["total_pages"]}</td>'
        html += f'<td>{ing["total_images"]}</td><td>{warn_flag}</td>'
        html += f'<td>{n_tasks}</td><td>{n_unmatched}</td>'

        if has_scores:
            if ev:
                awarded = ev["total_marks"]["awarded"]
                max_m   = ev["total_marks"]["max"]
                pct     = ev["total_marks"]["percentage"]
                pct_cls = "ok" if pct >= 70 else ("warn" if pct >= 40 else "err")
                html += f'<td>{awarded}/{max_m}</td><td><span class="{pct_cls}">{pct}%</span></td>'
            else:
                html += '<td>—</td><td>—</td>'

        html += f'<td>{status}</td></tr>'

    html += '</table></div>'
    return html


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Run pipeline on a folder of student PDFs and generate a review report.")
    parser.add_argument("student_dir", help="Folder containing student PDF files")
    parser.add_argument("--output-dir", required=True, help="Where to write extracted data and the HTML report")
    parser.add_argument("--lab-manual", help="Path to lab manual PDF (will be ingested + segmented if not already done)")
    parser.add_argument("--tasks-json", help="Path to already-segmented lab tasks JSON (skips lab processing)")
    parser.add_argument("--no-segment", action="store_true", help="Skip segmentation step (ingest only)")
    parser.add_argument("--skip-existing", action="store_true",
                        help="Skip segmentation/evaluation if output JSON already exists (saves API tokens on re-runs)")
    parser.add_argument("--evaluate", action="store_true", help="Run evaluation after segmentation (requires GROQ_API_KEY)")
    parser.add_argument("--rubric-json", help="Path to rubric.json (required for --evaluate if lab already processed)")
    args = parser.parse_args()

    student_dir = Path(args.student_dir)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not student_dir.exists():
        print(f"Error: student_dir not found: {student_dir}", file=sys.stderr)
        sys.exit(1)

    pdfs = sorted(student_dir.glob("*.pdf"))
    if not pdfs:
        print(f"No PDF files found in {student_dir}", file=sys.stderr)
        sys.exit(1)

    print(f"Found {len(pdfs)} student PDFs in {student_dir}\n")

    # ── Lab manual processing ──
    tasks_json_path = None
    lab_seg_path    = None
    rubric_path     = Path(args.rubric_json) if args.rubric_json else None

    if not args.no_segment:
        if args.tasks_json:
            tasks_json_path = Path(args.tasks_json)
            lab_seg_path    = tasks_json_path
            print(f"Using existing tasks JSON: {tasks_json_path}\n")
            # look for rubric alongside tasks JSON if not explicitly given
            if not rubric_path:
                candidate = tasks_json_path.parent / "rubric.json"
                if candidate.exists():
                    rubric_path = candidate
                    print(f"Found rubric: {rubric_path}\n")
        elif args.lab_manual:
            print("=== Processing lab manual ===")
            lab_out      = out_dir / "lab"
            lab_ing      = run_ingest(Path(args.lab_manual), lab_out)
            lab_seg_path = lab_out / "lab_manual_segmented.json"
            rubric_path  = lab_out / "rubric.json"
            if args.skip_existing and lab_seg_path.exists() and rubric_path.exists():
                print(f"  [skip] lab segmentation + rubric already exist")
            else:
                lab_seg_path = run_segment(lab_ing, "lab", generate_rubric=True)
            tasks_json_path = lab_seg_path
            print(f"Lab tasks: {tasks_json_path}")
            print(f"Rubric:    {rubric_path}\n")
        else:
            print("Warning: --no-segment not set but no --lab-manual or --tasks-json provided.")
            print("Skipping segmentation.\n")
            args.no_segment = True

    if args.evaluate and not rubric_path:
        print("Error: --evaluate requires --rubric-json or --lab-manual to generate one.", file=sys.stderr)
        sys.exit(1)

    # ── Process each student ──
    results = []
    for pdf in pdfs:
        print(f"=== {pdf.name} ===")
        student_out = out_dir / pdf.stem
        result = {"pdf": pdf, "error": None}

        try:
            t0 = time.time()
            ing_json = run_ingest(pdf, student_out)
            result["ingested"] = load_json(ing_json)
            result["ingested_json"] = ing_json

            # Always try to load existing segmented/evaluated JSONs for HTML rendering
            seg_json_candidate = student_out / f"{pdf.stem}_segmented.json"
            if seg_json_candidate.exists():
                result["segmented"] = load_json(seg_json_candidate)
                result["segmented_json"] = seg_json_candidate
            eval_json_candidate = student_out / f"{pdf.stem}_evaluated.json"
            if eval_json_candidate.exists():
                result["evaluated"] = load_json(eval_json_candidate)

            if not args.no_segment:
                seg_json = ing_json.parent / ing_json.name.replace("_ingested.json", "_segmented.json")
                if args.skip_existing and seg_json.exists():
                    print(f"  [skip] segmentation already exists: {seg_json.name}")
                else:
                    seg_json = run_segment(ing_json, "student", tasks_json_path)
                result["segmented"] = load_json(seg_json)
                result["segmented_json"] = seg_json

            if args.evaluate and result.get("segmented_json"):
                eval_json = student_out / f"{pdf.stem}_evaluated.json"
                if args.skip_existing and eval_json.exists():
                    print(f"  [skip] evaluation already exists: {eval_json.name}")
                else:
                    eval_json = run_evaluate(result["segmented_json"], lab_seg_path, rubric_path, student_out)
                result["evaluated"] = load_json(eval_json)

            elapsed = time.time() - t0
            print(f"  Done in {elapsed:.1f}s\n")
        except Exception as e:
            print(f"  ERROR: {e}\n", file=sys.stderr)
            result["error"] = str(e)
            if "ingested" not in result:
                result["ingested"] = {"source": pdf.name, "total_pages": 0,
                                       "total_images": 0, "total_flagged_images": 0, "pages": []}

        results.append(result)

    # ── Generate HTML report ──
    print("Generating HTML report...")
    html = HTML_HEAD
    html += f'<div class="header"><h1>Pipeline Extraction Review</h1>'
    html += f'<span class="meta">{len(results)} students · {sum(r["ingested"]["total_images"] for r in results)} total images extracted</span></div>'
    html += build_summary_html(results)

    lab_tasks = load_json(lab_seg_path).get("tasks", {}) if lab_seg_path and lab_seg_path.exists() else {}

    for idx, r in enumerate(results):
        html += build_student_html(
            r["pdf"].stem, idx,
            r["ingested"],
            r.get("segmented"),
            r.get("evaluated"),
            lab_tasks=lab_tasks,
        )

    html += HTML_SCRIPTS + "</body></html>"

    report_path = out_dir / "review.html"
    with open(report_path, "w", encoding="utf-8") as f:
        f.write(html)

    print(f"\nReport saved: {report_path}")
    print(f"Open in browser: file://{report_path.resolve()}")


if __name__ == "__main__":
    main()
