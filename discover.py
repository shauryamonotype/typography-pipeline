#!/usr/bin/env python3
"""
Typography Data Point Discovery Pipeline
-----------------------------------------
Extracts text and images from brand guidelines PDFs and saves them as
structured JSON files for analysis by Claude Code (no API key required).

Modes:
    python discover.py --extract                # Extract all PDFs → JSON
    python discover.py --extract --brand uber   # Extract one brand
    python discover.py --extract --force        # Re-extract even if exists
    python discover.py --list                   # List available PDFs

The extracted files go to output/extracted/{brand}_text.json and can be
read directly by Claude Code in conversation for Pass 1 (per-brand
analysis) and Pass 2 (cross-brand synthesis).

If you have an Anthropic API key, you can also run the full automated
pipeline:
    python discover.py --api                    # Full pipeline via API
    python discover.py --api --pass1-only       # Only Pass 1
    python discover.py --api --pass2-only       # Only Pass 2
    python discover.py --api --brand uber       # Single brand
"""

import argparse
import base64
import json
import logging
import os
import random
import re
import sys
import time
from pathlib import Path

import fitz  # pymupdf

# Load .env file from the same directory as this script
_env_path = Path(__file__).parent / ".env"
if _env_path.exists():
    with open(_env_path) as _f:
        for _line in _f:
            _line = _line.strip()
            if _line and not _line.startswith("#") and "=" in _line:
                _key, _, _val = _line.partition("=")
                os.environ.setdefault(_key.strip(), _val.strip().strip("\"'"))


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

BRAND_GUIDELINES_DIR = Path("/Users/shauryapratap/Downloads/Brand Guidelines")
OUTPUT_DIR = Path(__file__).parent / "output"
DISCOVERY_DIR = OUTPUT_DIR / "discovery"
EXTRACTED_DIR = OUTPUT_DIR / "extracted"
REPORT_PATH = OUTPUT_DIR / "typography_taxonomy_report.md"

MODEL_MAIN = "claude-opus-4-6"
MODEL_BATCH = "claude-sonnet-4-6"

MAX_TOKENS_RESPONSE = 8192
TEXT_PAGE_THRESHOLD = 100
CONTEXT_TOKEN_BUDGET = 80_000
IMAGE_DPI = 150
PASS2_BATCH_SIZE = 5

TYPOGRAPHY_KEYWORDS = {
    "typography", "typeface", "font", "fonts", "headline", "headlines",
    "body copy", "body text", "line height", "letter spacing", "kerning",
    "leading", "tracking", "weight", "type size", "font size",
    "caption", "subhead", "subheading", "legibility", "readability",
}

# ---------------------------------------------------------------------------
# Prompts (used only in --api mode)
# ---------------------------------------------------------------------------

PASS1_PROMPT = """You are analyzing a brand guidelines document to understand what typography-related \
information it contains. Do NOT try to fit findings into any predefined structure.
Instead, go through the document carefully and produce a raw inventory of every \
typography-related data point, rule, specification, or guidance you find.

For each item, record:
- **what**: The specific data point or rule (e.g., "headline font size is 48pt", \
  "never use italic for headlines", "line height should be 130% for body")
- **specificity**: Is this a hard number, a named value, a qualitative guideline, \
  or a visual-only example?
  - "exact" = specific number or named value (e.g., "48pt", "Helvetica Bold", "#FF0000")
  - "range" = a range or bounded guidance (e.g., "50-75 characters per line")
  - "qualitative" = described but not quantified (e.g., "comfortable line spacing", \
    "keep headlines short")
  - "visual_only" = shown in an example image but not described in text
  - "negative" = a don't/avoid rule (e.g., "do not warp text")
- **category**: Your best guess at a loose category (e.g., "font choice", "sizing", \
  "spacing", "color", "alignment", "casing", "restrictions")
- **applies_to**: What element this applies to (e.g., "headlines", "body copy", \
  "legal text", "all text", "tagline", "subheads")
- **verbatim**: The exact wording or description from the document, if available

Output as a JSON array of objects. Include EVERYTHING typography-related, even if it \
seems minor. Include type-on-color, type-in-layout, type-in-motion guidelines. Cast a wide net.

Also, at the end of the array, add a "meta" object with:
- brand_name (infer from the document)
- document_type (e.g., "full brand guidelines", "typography cheatsheet", "visual identity manual")
- how_detailed_is_typography_section: "minimal" | "moderate" | "comprehensive"
- estimated_pages_on_typography: number
- notable_absences: list of things you'd expect to see in typography guidelines that are NOT present

Return ONLY the JSON array with no additional text."""

PASS2_PROMPT = """You have raw typography data point inventories from multiple brand guidelines documents.
Analyze them to produce a structured report covering all of the following sections:

## 1. Data Point Taxonomy
Group all discovered data points into a hierarchical taxonomy. For each leaf-level \
data point, note:
- How many brands specify it
- Whether brands tend to give exact values, ranges, qualitative guidance, or visual examples
- Example values from 2-3 different brands to show how it's expressed

## 2. Specificity Spectrum
For each data point category, describe the spectrum of precision across brands:
- Some give exact pixel/point values
- Some give named scales or styles
- Some only show visual examples
Map this so we understand what level of precision to expect per data point.

## 3. Universals vs. Outliers
- What data points do nearly ALL brands specify?
- What do only a few brands specify?
- Any surprising or unusual data points unique to one brand?

## 4. Gaps and Patterns
- What do brands commonly NOT specify that would be useful for an audit tool?
- Are there patterns by industry or brand maturity?
- Which brands have the most vs. least detailed typography sections?

## 5. Recommended Schema
Based on this empirical analysis, propose an extraction schema that:
- Covers all commonly-found data points as required fields
- Has optional fields for rarer data points
- Handles the specificity spectrum (exact vs. qualitative vs. visual-only)
- Would work for automated brand compliance auditing

Format the schema as a JSON object with field names, types, and descriptions.

Write the full report in Markdown. Be specific and data-driven — reference actual brand names and values."""

PASS2_PARTIAL_PROMPT = """You have raw typography data point inventories from a batch of brand guidelines.
Produce a compact JSON summary with the following structure:
{
  "brands_processed": ["brand1", "brand2", ...],
  "data_points": [
    {"what": "...", "category": "...", "specificity": "...", "applies_to": "...", "brands": ["..."]}
  ],
  "meta_summary": {
    "most_detailed": "brand_name",
    "least_detailed": "brand_name",
    "notable_patterns": ["...", "..."]
  }
}
Deduplicate similar data points (merge them, listing all brand names that share them).
Return ONLY the JSON object."""

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# PDF Processing
# ---------------------------------------------------------------------------

def extract_pages(pdf_path: Path) -> list[dict]:
    """Extract all pages from a PDF as text or rendered image dicts."""
    doc = fitz.open(str(pdf_path))
    pages = []
    text_count = 0
    image_count = 0

    for i, page in enumerate(doc):
        text = page.get_text("text").strip()
        if len(text) >= TEXT_PAGE_THRESHOLD:
            pages.append({"type": "text", "page_num": i + 1, "content": text})
            text_count += 1
        else:
            pix = page.get_pixmap(dpi=IMAGE_DPI)
            png_bytes = pix.tobytes("png")
            pages.append({"type": "image", "page_num": i + 1, "png_bytes": png_bytes})
            image_count += 1

    doc.close()
    logger.info(f"  Extracted {len(pages)} pages: {text_count} text, {image_count} image")
    return pages


def filter_typography_pages(pages: list[dict]) -> list[dict]:
    """Keep only pages relevant to typography (and their adjacent pages for context)."""
    keep_indices = set()

    for i, page in enumerate(pages):
        if page["type"] == "text":
            text_lower = page["content"].lower()
            if any(kw in text_lower for kw in TYPOGRAPHY_KEYWORDS):
                keep_indices.add(i)
                if i > 0:
                    keep_indices.add(i - 1)
                if i < len(pages) - 1:
                    keep_indices.add(i + 1)

    if not keep_indices:
        logger.warning("  No typography keywords found — keeping all pages")
        return pages

    filtered = [pages[i] for i in sorted(keep_indices)]
    logger.info(f"  Filtered to {len(filtered)} typography-relevant pages (from {len(pages)})")
    return filtered


def estimate_tokens(pages: list[dict]) -> int:
    """Rough token estimate from text content (images not counted)."""
    total_chars = sum(len(p["content"]) for p in pages if p["type"] == "text")
    return total_chars // 4


def build_content_blocks(pages: list[dict], prompt_text: str) -> list[dict]:
    """Convert page dicts to Anthropic API content blocks, with prompt appended last."""
    blocks = []

    for page in pages:
        if page["type"] == "text":
            blocks.append({
                "type": "text",
                "text": f"[Page {page['page_num']}]\n{page['content']}"
            })
        else:
            b64 = base64.standard_b64encode(page["png_bytes"]).decode("ascii")
            blocks.append({
                "type": "image",
                "source": {
                    "type": "base64",
                    "media_type": "image/png",
                    "data": b64,
                }
            })

    blocks.append({"type": "text", "text": prompt_text})
    return blocks


def brand_name_from_path(pdf_path: Path) -> str:
    """Derive a clean brand name slug from the PDF filename."""
    name = pdf_path.stem.lower()
    name = re.sub(r"[\s\-]+", "_", name)
    name = re.sub(r"[^a-z0-9_]", "", name)
    name = name.strip("_")
    return name

# ---------------------------------------------------------------------------
# Extract Mode (no API key needed)
# ---------------------------------------------------------------------------

def run_extract(brand_filter: str | None, force: bool) -> None:
    """Extract text from PDFs and save as JSON for Claude Code analysis."""
    EXTRACTED_DIR.mkdir(parents=True, exist_ok=True)

    pdfs = sorted(BRAND_GUIDELINES_DIR.glob("*.pdf"))
    if not pdfs:
        logger.error(f"No PDFs found in {BRAND_GUIDELINES_DIR}")
        sys.exit(1)

    logger.info(f"Found {len(pdfs)} PDF(s) in {BRAND_GUIDELINES_DIR}")

    for pdf_path in pdfs:
        brand_name = brand_name_from_path(pdf_path)

        if brand_filter and brand_filter.lower() not in brand_name:
            continue

        output_path = EXTRACTED_DIR / f"{brand_name}_text.json"

        if output_path.exists() and not force:
            logger.info(f"[{brand_name}] Skipping — already exists (use --force)")
            continue

        logger.info(f"[{brand_name}] Extracting: {pdf_path.name}")
        doc = fitz.open(str(pdf_path))
        pages = []
        text_pages = 0
        image_pages = 0

        for i, page in enumerate(doc):
            text = page.get_text("text").strip()
            if len(text) >= TEXT_PAGE_THRESHOLD:
                pages.append({"page": i + 1, "type": "text", "content": text})
                text_pages += 1
            else:
                pages.append({
                    "page": i + 1,
                    "type": "image_only",
                    "content": text if text else "[no text - design page]",
                })
                image_pages += 1

        doc.close()

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(pages, f, indent=2, ensure_ascii=False)

        logger.info(f"  {len(pages)} pages ({text_pages} text, {image_pages} image-only) → {output_path.name}")

    logger.info("Extraction complete. Feed the JSON files to Claude Code for analysis.")


def run_list() -> None:
    """List all available PDFs with brand name slugs."""
    pdfs = sorted(BRAND_GUIDELINES_DIR.glob("*.pdf"))
    if not pdfs:
        logger.error(f"No PDFs found in {BRAND_GUIDELINES_DIR}")
        sys.exit(1)

    print(f"\n{'Brand Slug':<40} {'Filename'}")
    print("─" * 80)
    for pdf_path in pdfs:
        brand_name = brand_name_from_path(pdf_path)
        print(f"{brand_name:<40} {pdf_path.name}")
    print(f"\nTotal: {len(pdfs)} PDFs")

# ---------------------------------------------------------------------------
# API Mode (requires ANTHROPIC_API_KEY)
# ---------------------------------------------------------------------------

def call_claude(client, messages: list[dict],
                max_tokens: int = MAX_TOKENS_RESPONSE,
                model: str = MODEL_MAIN) -> str:
    """Call Claude with exponential backoff on rate limits and 5xx errors."""
    import anthropic as _anthropic
    max_retries = 5
    for attempt in range(max_retries):
        try:
            response = client.messages.create(
                model=model,
                max_tokens=max_tokens,
                messages=messages,
            )
            return response.content[0].text
        except _anthropic.RateLimitError:
            wait = min(60, 2 ** attempt) + random.uniform(-0.5, 0.5)
            logger.warning(f"  Rate limit — retrying in {wait:.1f}s (attempt {attempt + 1}/{max_retries})")
            time.sleep(wait)
        except _anthropic.APIStatusError as e:
            if e.status_code >= 500:
                wait = min(60, 2 ** attempt) + random.uniform(-0.5, 0.5)
                logger.warning(f"  Server error {e.status_code} — retrying in {wait:.1f}s")
                time.sleep(wait)
            else:
                raise
    raise RuntimeError(f"Claude API failed after {max_retries} retries")


def parse_json_response(raw: str):
    """Parse JSON from Claude response, handling markdown code fences and prose preamble."""
    text = raw.strip()

    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    fence_match = re.search(r"```(?:json)?\s*([\s\S]+?)```", text)
    if fence_match:
        try:
            return json.loads(fence_match.group(1).strip())
        except json.JSONDecodeError:
            pass

    for open_char, close_char in [("[", "]"), ("{", "}")]:
        try:
            start = text.index(open_char)
            end = text.rindex(close_char) + 1
            return json.loads(text[start:end])
        except (ValueError, json.JSONDecodeError):
            continue

    raise ValueError(f"Could not extract JSON. Response start: {raw[:300]!r}")


def run_pass1_single(brand_name: str, pdf_path: Path, client, force: bool = False):
    """Process one brand guidelines PDF via API and save a raw discovery JSON."""
    output_path = DISCOVERY_DIR / f"{brand_name}_raw.json"

    if output_path.exists() and not force:
        logger.info(f"[{brand_name}] Skipping — already exists (use --force)")
        with open(output_path, encoding="utf-8") as f:
            return json.load(f)

    logger.info(f"[{brand_name}] Processing: {pdf_path.name}")

    pages = extract_pages(pdf_path)
    token_estimate = estimate_tokens(pages)
    logger.info(f"  Estimated tokens: ~{token_estimate:,}")

    if token_estimate > CONTEXT_TOKEN_BUDGET:
        logger.warning(f"  Exceeds budget — filtering to typography pages")
        pages = filter_typography_pages(pages)

    content_blocks = build_content_blocks(pages, PASS1_PROMPT)
    messages = [{"role": "user", "content": content_blocks}]

    logger.info(f"  Calling Claude ({len(pages)} pages)...")
    raw = call_claude(client, messages)
    parsed = parse_json_response(raw)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(parsed, f, indent=2, ensure_ascii=False)

    data_points = [item for item in parsed if "what" in item]
    logger.info(f"  Saved {len(data_points)} data points → {output_path.name}")
    return parsed


def run_pass1(brand_filter, force, client):
    """Run Pass 1 across all brand PDFs."""
    DISCOVERY_DIR.mkdir(parents=True, exist_ok=True)

    pdfs = sorted(BRAND_GUIDELINES_DIR.glob("*.pdf"))
    if not pdfs:
        logger.error(f"No PDFs found in {BRAND_GUIDELINES_DIR}")
        sys.exit(1)

    logger.info(f"Found {len(pdfs)} PDF(s)")

    results = {}
    for pdf_path in pdfs:
        brand_name = brand_name_from_path(pdf_path)
        if brand_filter and brand_filter.lower() not in brand_name:
            continue
        data = run_pass1_single(brand_name, pdf_path, client, force=force)
        if data is not None:
            results[brand_name] = data

    logger.info(f"Pass 1 complete: {len(results)} brand(s)")
    return results


def run_pass2(inventories, client):
    """Run Pass 2: synthesize all brand inventories into a taxonomy report."""
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    if inventories is None:
        json_files = sorted(DISCOVERY_DIR.glob("*_raw.json"))
        if not json_files:
            logger.error(f"No discovery JSONs found in {DISCOVERY_DIR}. Run Pass 1 first.")
            sys.exit(1)
        inventories = {}
        for jf in json_files:
            brand = jf.stem.replace("_raw", "")
            with open(jf, encoding="utf-8") as f:
                inventories[brand] = json.load(f)
        logger.info(f"Loaded {len(inventories)} brand inventory file(s)")

    if not inventories:
        logger.error("No inventories to synthesize.")
        sys.exit(1)

    payload = json.dumps(inventories, indent=2, ensure_ascii=False)
    total_chars = len(payload)
    token_estimate = total_chars // 4
    logger.info(f"Pass 2: {len(inventories)} brands, ~{token_estimate:,} tokens")

    n = len(inventories)
    content = (
        f"Here are typography data point inventories from {n} brand guidelines:\n\n"
        f"{payload}\n\n{PASS2_PROMPT}"
    )
    messages = [{"role": "user", "content": content}]
    logger.info(f"  Synthesizing...")
    report = call_claude(client, messages, model=MODEL_MAIN)

    with open(REPORT_PATH, "w", encoding="utf-8") as f:
        f.write(report)

    logger.info(f"Pass 2 complete → {REPORT_PATH}")


def run_api_mode(args):
    """Run the full API-based pipeline (requires ANTHROPIC_API_KEY)."""
    try:
        import anthropic
    except ImportError:
        logger.error("Install anthropic: pip install anthropic")
        sys.exit(1)

    if not os.environ.get("ANTHROPIC_API_KEY"):
        logger.error("ANTHROPIC_API_KEY not set. Add it to .env or export it.")
        sys.exit(1)

    client = anthropic.Anthropic()

    if args.pass2_only:
        run_pass2(inventories=None, client=client)
    elif args.pass1_only:
        run_pass1(brand_filter=args.brand, force=args.force, client=client)
    else:
        inventories = run_pass1(brand_filter=args.brand, force=args.force, client=client)
        if not args.brand:
            run_pass2(inventories=inventories, client=client)
        else:
            logger.info("Single-brand mode — skipping Pass 2.")

# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Typography data discovery pipeline for brand guidelines PDFs"
    )

    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--extract", action="store_true",
                      help="Extract PDF text to JSON (no API key needed)")
    mode.add_argument("--list", action="store_true",
                      help="List available brand guideline PDFs")
    mode.add_argument("--api", action="store_true",
                      help="Run full pipeline via Anthropic API (requires key)")

    parser.add_argument("--brand", default=None,
                        help="Process only brands whose name contains this string")
    parser.add_argument("--force", action="store_true",
                        help="Re-run even if output already exists")
    parser.add_argument("--pass1-only", action="store_true",
                        help="(API mode) Only run Pass 1")
    parser.add_argument("--pass2-only", action="store_true",
                        help="(API mode) Only run Pass 2")

    args = parser.parse_args()

    if args.extract:
        run_extract(brand_filter=args.brand, force=args.force)
    elif args.list:
        run_list()
    elif args.api:
        run_api_mode(args)


if __name__ == "__main__":
    main()
