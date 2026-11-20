"""HTML (SEC) -> Text mit Tabellen als ' | '-Zeilen. Aufruf: python -I -X utf8 h2t.py <in.htm> [...]"""
import html, re, sys
for fn in sys.argv[1:]:
    t = open(fn, encoding="utf-8", errors="ignore").read()
    t = re.sub(r"(?is)<(script|style|ix:header).*?</\1>", "", t)
    t = re.sub(r"(?i)</(p|div|tr|li|h\d)>", "\n", t); t = re.sub(r"(?i)</t[dh]>", " | ", t)
    t = html.unescape(re.sub(r"<[^>]+>", "", t)); t = re.sub(r"[ \t\xa0]+", " ", t)
    t = re.sub(r"(\s*\|\s*)+", " | ", t); t = re.sub(r"\n\s*\n+", "\n", t)
    open(fn.rsplit(".", 1)[0] + ".txt", "w", encoding="utf-8").write(t); print(fn, len(t.splitlines()))
