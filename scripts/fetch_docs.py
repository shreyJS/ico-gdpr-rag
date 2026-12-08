"""Download a fixed list of ICO guidance pages into data/raw/*.txt.

ICO website text is published under the Open Government Licence v3.0, which allows reuse with
attribution. We fetch a small, fixed list politely (one request per second, identifiable UA).

Run:  python scripts/fetch_docs.py
"""

from __future__ import annotations

import datetime as dt
import hashlib
import re
import time
from pathlib import Path

import requests
from bs4 import BeautifulSoup

BASE = "https://ico.org.uk/for-organisations/"
URLS = [
    BASE + "uk-gdpr-guidance-and-resources/lawful-basis/a-guide-to-lawful-basis/",
    BASE
    + "uk-gdpr-guidance-and-resources/lawful-basis/a-guide-to-lawful-basis/legitimate-interests/",
    BASE + "uk-gdpr-guidance-and-resources/lawful-basis/a-guide-to-lawful-basis/legal-obligation/",
    BASE + "uk-gdpr-guidance-and-resources/lawful-basis/a-guide-to-lawful-basis/contract/",
    BASE + "uk-gdpr-guidance-and-resources/lawful-basis/a-guide-to-lawful-basis/public-task",
    BASE
    + "uk-gdpr-guidance-and-resources/data-protection-principles/a-guide-to-the-data-protection-principles/",
    BASE
    + "uk-gdpr-guidance-and-resources/data-protection-principles/a-guide-to-the-data-protection-principles/storage-limitation/",
    BASE
    + "uk-gdpr-guidance-and-resources/data-protection-principles/a-guide-to-the-data-protection-principles/data-minimisation/",
    BASE + "guide-to-dp/guide-to-the-uk-gdpr/personal-data-breaches",
    BASE + "report-a-breach/personal-data-breach/",
    BASE
    + "uk-gdpr-guidance-and-resources/accountability-and-governance/guide-to-accountability-and-governance/data-protection-impact-assessments",
    BASE
    + "uk-gdpr-guidance-and-resources/accountability-and-governance/data-protection-impact-assessments-dpias/what-is-a-dpia",
    BASE
    + "uk-gdpr-guidance-and-resources/accountability-and-governance/data-protection-impact-assessments-dpias/when-do-we-need-to-do-a-dpia",
    BASE
    + "uk-gdpr-guidance-and-resources/accountability-and-governance/data-protection-impact-assessments-dpias/how-do-we-do-a-dpia",
    BASE
    + "uk-gdpr-guidance-and-resources/artificial-intelligence/guidance-on-ai-and-data-protection/how-do-we-ensure-lawfulness-in-ai",
    BASE
    + "uk-gdpr-guidance-and-resources/artificial-intelligence/guidance-on-ai-and-data-protection/what-are-the-accountability-and-governance-implications-of-ai/",
    BASE
    + "uk-gdpr-guidance-and-resources/artificial-intelligence/guidance-on-ai-and-data-protection/how-do-we-ensure-individual-rights-in-our-ai-systems",
    BASE
    + "uk-gdpr-guidance-and-resources/individual-rights/automated-decision-making/how-do-we-carry-out-adm-lawfully/",
]
HEADERS = {"User-Agent": "ico-gdpr-rag-portfolio/0.1 (+https://github.com/shreyJS/ico-gdpr-rag)"}
OUT = Path("data/raw")


def html_to_text(html: str) -> tuple[str, str]:
    """Return (title, text). Headings become '## ' lines so the chunker can use them."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "nav", "header", "footer", "aside", "form", "noscript"]):
        tag.decompose()
    h1 = soup.find("h1")
    title = h1.get_text(" ", strip=True) if h1 else (soup.title.string or "ICO guidance").strip()
    root = soup.find("main") or soup.find("article") or soup.body or soup
    lines: list[str] = []
    for el in root.find_all(["h1", "h2", "h3", "h4", "p", "li"]):
        text = el.get_text(" ", strip=True)
        if not text:
            continue
        if el.name in ("h2", "h3", "h4"):
            lines.append(f"\n## {text}\n")
        elif el.name == "li":
            lines.append(f"- {text}")
        elif el.name == "p":
            lines.append(f"\n{text}\n")
    body = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
    return title, body


def slug(url: str) -> str:
    tail = "-".join(url.rstrip("/").split("/")[-2:]).lower()
    name = re.sub(r"[^a-z0-9]+", "-", tail).strip("-")[:60]
    return f"{name}-{hashlib.md5(url.encode()).hexdigest()[:6]}"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ok = 0
    for url in URLS:
        try:
            r = requests.get(url, headers=HEADERS, timeout=30)
            r.raise_for_status()
        except requests.RequestException as exc:
            print(f"SKIP {url}\n     {exc}")
            continue
        title, body = html_to_text(r.text)
        if len(body) < 400:
            print(f"SKIP (too little text: {len(body)} chars) {url}")
            continue
        header = (
            f"TITLE: {title}\nURL: {url}\nLICENCE: Open Government Licence v3.0 (c) ICO\n"
            f"FETCHED: {dt.date.today().isoformat()}\n\n"
        )
        (OUT / f"{slug(url)}.txt").write_text(header + body, encoding="utf-8")
        print(f"OK   {title} ({len(body)} chars)")
        ok += 1
        time.sleep(1)
    print(f"\n{ok}/{len(URLS)} pages saved to {OUT}/")


if __name__ == "__main__":
    main()
