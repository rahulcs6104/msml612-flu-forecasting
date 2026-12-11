"""Build the final report PDF from report/final_report.md.

usage (from the repo root, needs markdown-it-py and playwright with Chromium):
    python report/build_pdf.py report/final_report.md report/MSML612_Final_Report.pdf
"""
import re
import sys
from pathlib import Path

from markdown_it import MarkdownIt
from playwright.sync_api import sync_playwright

src = Path(sys.argv[1]).resolve()
out = Path(sys.argv[2]).resolve()
text = src.read_text()

# Title block: everything before the first horizontal rule.
head, body = text.split("\n---\n", 1)
lines = [l for l in head.strip().splitlines() if l.strip()]
title = lines[0].lstrip("# ").strip()
meta = []
for l in lines[1:]:
    m = re.match(r"\*\*(.+?):\*\*\s*(.+)", l)
    k, v = m.group(1), m.group(2)
    if v.startswith("http"):
        v = f'<a href="{v}">{v}</a>'
    meta.append(f"<div><b>{k}:</b> {v}</div>")

md = MarkdownIt("commonmark").enable("table")
html = md.render(body)
html = html.replace("<hr />", "")
html = re.sub(r"<p><strong>(Figure \d+\.)</strong>", r'<p class="caption"><strong>\1</strong>', html)
html = re.sub(r"<p><strong>(Table \d+\.)</strong>", r'<p class="tcaption"><strong>\1</strong>', html)
html = re.sub(r'<p><img src="([^"]+)" alt="([^"]*)" /></p>',
              lambda m: f'<p class="fig{" tall" if "architecture" in m.group(1) else ""}">'
                        f'<img src="{(src.parent / m.group(1)).resolve().as_uri()}" '
                        f'alt="{m.group(2)}" /></p>', html)
html = re.sub(r"<td>([^<]{1,16})</td>", r'<td class="n">\1</td>', html)
html = re.sub(r"<td><strong>([^<]{1,16})</strong></td>", r'<td class="n"><strong>\1</strong></td>', html)
html = html.replace("<p><strong>Reproducing the results.</strong>", '<p class="keep"><strong>Reproducing the results.</strong>')
html = html.replace("<p><strong>Tools.</strong></p>", '<p class="keep"><strong>Tools.</strong></p>')

css = """
@page { size: Letter; margin: 0.9in 0.9in 0.85in 0.9in; }
body { font-family: 'Times New Roman', Times, serif; font-size: 11pt; line-height: 1.33;
       color: #111; }
.title { text-align: center; margin-bottom: 18pt; }
.title h1 { font-size: 17pt; margin: 0 0 10pt 0; line-height: 1.25; }
.title div { font-size: 11pt; margin: 2pt 0; }
a { color: #1a55b0; text-decoration: none; }
h2 { font-size: 13.5pt; margin: 16pt 0 6pt 0; break-after: avoid; }
h3 { font-size: 12pt; margin: 12pt 0 4pt 0; break-after: avoid; }
p { margin: 0 0 7pt 0; text-align: justify; }
ul, ol { margin: 0 0 7pt 0; padding-left: 20pt; }
li { margin-bottom: 3pt; text-align: justify; }
blockquote { margin: 8pt 24pt; }
table { border-collapse: collapse; margin: 4pt auto 10pt auto; font-size: 9.2pt;
        break-inside: avoid; line-height: 1.25; }
th { border-top: 1.2px solid #222; border-bottom: 0.8px solid #222; padding: 3pt 6pt;
     text-align: left; font-weight: bold; }
td { padding: 2.5pt 6pt; border-bottom: 0.4px solid #ddd; }
tr:last-child td { border-bottom: 1.2px solid #222; }
p.tcaption { break-after: avoid; font-size: 10pt; margin-top: 8pt; text-align: left; }
p.fig { text-align: center; margin: 8pt 0 3pt 0; break-inside: avoid; break-after: avoid; }
p.fig img { max-width: 100%; max-height: 3.0in; }
p.fig.tall img { max-height: 5.4in; }
td.n { white-space: nowrap; }
p.keep { break-after: avoid; }
p.caption { font-size: 9.6pt; color: #333; margin-bottom: 10pt; text-align: left; }
code { font-family: Menlo, Consolas, monospace; font-size: 8.6pt; }
pre { background: #f6f6f4; padding: 7pt 9pt; font-size: 8.4pt; line-height: 1.35;
      break-inside: avoid; white-space: pre-wrap; }
pre code { font-size: 8.4pt; }
h2 + ol li { text-align: left; font-size: 9.6pt; margin-bottom: 2pt; }
"""

doc = f"""<!DOCTYPE html><html><head><meta charset="utf-8"><title>{title}</title>
<style>{css}</style></head><body>
<div class="title"><h1>{title}</h1>{''.join(meta)}</div>
{html}
</body></html>"""

tmp = out.with_suffix(".html")
tmp.write_text(doc)
with sync_playwright() as p:
    b = p.chromium.launch()
    page = b.new_page()
    page.goto(tmp.as_uri())
    page.wait_for_load_state("networkidle")
    page.pdf(path=str(out), format="Letter", print_background=True,
             display_header_footer=True, header_template="<span></span>",
             footer_template='<div style="width:100%;text-align:center;font-size:9pt;'
                             'font-family:Times New Roman,serif;color:#555">'
                             '<span class="pageNumber"></span></div>',
             margin={"top": "0.9in", "bottom": "0.85in", "left": "0.9in", "right": "0.9in"})
    b.close()
tmp.unlink()
print("wrote", out)
