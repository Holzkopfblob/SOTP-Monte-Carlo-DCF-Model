"""PDF → .txt daneben (Seitenmarken „=== Seite n ===“), zum Greppen von Geschäftsberichten.
pypdf liegt im globalen Python (nicht in .venv):  python -P -E scripts/pdf_text.py <pdf> [...]"""
import sys

from pypdf import PdfReader

for p in sys.argv[1:]:
    r = PdfReader(p)
    with open(p[:-4] + ".txt", "w", encoding="utf-8") as o:
        for i, pg in enumerate(r.pages, 1):
            o.write(f"\n=== Seite {i} ===\n" + (pg.extract_text() or ""))
    print(p, len(r.pages))
