#!/usr/bin/env python3
"""
ingest.py — Stage 0
Extracts text and embedded images from a PDF, page by page.
Output: JSON file at <output_dir>/<pdf_stem>_ingested.json

Usage:
    python3 ingest.py <path_to_pdf> --output-dir <dir>

Output structure:
{
  "source": "filename.pdf",
  "total_pages": 7,
  "total_images": 8,
  "pages": [
    {
      "page_num": 1,
      "text": "...",
      "images": [
        {
          "path": "output_dir/filename_p1_img0.png",
          "width": 800,
          "height": 600,
          "size_bytes": 12345,
          "possibly_decorative": false
        }
      ]
    }
  ]
}

Note: ALL images are kept. Small images are flagged with possibly_decorative=true
but never silently dropped — downstream stages decide what to use.
"""

import argparse
import json
import sys
from pathlib import Path

import fitz  # PyMuPDF

SMALL_IMAGE_THRESHOLD_BYTES = 2000  # below this, flagged as possibly decorative (but still kept)


def extract_page_text(page: fitz.Page) -> str:
    # Extract text from a page, preserving rough layout
    return page.get_text("text").strip()


def extract_page_images(page: fitz.Page, doc: fitz.Document, output_dir: Path, stem: str, page_num: int) -> list:
    #Extract ALL embedded raster images from a page, Returns list of image metadata
    images = []
    img_list = page.get_images(full=True)

    for img_idx, img in enumerate(img_list):
        xref = img[0]
        try:
            pix = fitz.Pixmap(doc, xref)

            # Convert CMYK or other non-RGB to RGB
            if pix.n - pix.alpha > 3:
                pix = fitz.Pixmap(fitz.csRGB, pix)

            out_path = output_dir / f"{stem}_p{page_num}_img{img_idx}.png"
            pix.save(str(out_path))

            size_bytes = out_path.stat().st_size
            possibly_decorative = size_bytes < SMALL_IMAGE_THRESHOLD_BYTES

            if possibly_decorative:
                print(f"    [flag] img{img_idx}: {size_bytes}B — small, possibly decorative but kept", file=sys.stderr)

            images.append({
                "path": str(out_path),
                "width": pix.width,
                "height": pix.height,
                "size_bytes": size_bytes,
                "possibly_decorative": possibly_decorative,
            })

        except Exception as e:
            print(f"  [warn] page {page_num} img {img_idx}: {e}", file=sys.stderr)

    return images


def ingest_pdf(pdf_path: str, output_dir: str) -> tuple:
    pdf_path = Path(pdf_path)
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    stem = pdf_path.stem
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Ingesting: {pdf_path.name}")
    print(f"Output dir: {out_dir}")

    doc = fitz.open(str(pdf_path))
    print(f"Pages: {len(doc)}")

    pages = []
    total_images = 0
    total_flagged = 0

    for page in doc:
        #for terminal tracking
        page_num = page.number + 1  # 1-indexed
        print(f"  Page {page_num}/{len(doc)}...", end=" ", flush=True)

        
        text = extract_page_text(page)
        images = extract_page_images(page, doc, out_dir, stem, page_num)

        total_images += len(images)
        flagged = sum(1 for img in images if img["possibly_decorative"])
        total_flagged += flagged

        #json format to store text+image page wise for each person
        pages.append({
            "page_num": page_num,
            "text": text,
            "images": images,
        })

        print(f"text={len(text)} chars, images={len(images)}" + (f" ({flagged} flagged)" if flagged else ""))

    #final json format
    result = {
        "source": pdf_path.name,
        "total_pages": len(doc),
        "total_images": total_images,
        "total_flagged_images": total_flagged,
        "pages": pages,
    }

    out_json = out_dir / f"{stem}_ingested.json"
    with open(out_json, "w") as f:
        json.dump(result, f, indent=2)

    print(f"\nDone. {total_images} images extracted ({total_flagged} flagged as possibly decorative).")
    print(f"JSON saved: {out_json}")
    return result, out_json


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Ingest a PDF into text + images per page.")
    parser.add_argument("pdf", help="Path to PDF file")
    parser.add_argument("--output-dir", required=True,
                        help="Directory for extracted images and JSON output")
    args = parser.parse_args()

    ingest_pdf(args.pdf, args.output_dir)
