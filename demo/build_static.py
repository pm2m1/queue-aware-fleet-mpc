"""Build the demo as a static site (for GitHub Pages): the page with its document head, plus the recorded episodes.

    python demo/build_static.py _site

Live runs need demo/server.py and the simulator, so on a static host the page hides its "Run live" button by itself.
"""
import os, sys, shutil

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.abspath(sys.argv[1] if len(sys.argv) > 1 else "_site")
HEAD = ('<!doctype html>\n<html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">'
        '<style>:root{padding-top:env(safe-area-inset-top,0px);padding-bottom:env(safe-area-inset-bottom,0px)}[hidden]{display:none!important}</style>'
        '</head><body>\n')

shutil.rmtree(OUT, ignore_errors=True); os.makedirs(os.path.join(OUT, "data"))
page = open(os.path.join(HERE, "index.html"), encoding="utf-8").read()
open(os.path.join(OUT, "index.html"), "w", encoding="utf-8").write(HEAD + page + "\n</body></html>\n")
for f in ("brooklyn.json", "shenzhen.json"):
    shutil.copy(os.path.join(HERE, "data", f), os.path.join(OUT, "data", f))
open(os.path.join(OUT, ".nojekyll"), "w").close()
print("built", OUT, sorted(os.listdir(OUT)))
