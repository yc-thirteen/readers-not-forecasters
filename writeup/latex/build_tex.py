"""Assemble the paper drafts (markdown) into writeup/latex/paper.tex.

Source comments (<!-- ... -->) become LaTeX % comments, so the sources and CHECK notes stay in the .tex but not in the
PDF. Tables come from writeup/tables/*.md; figures from writeup/figures/*.png (their titles are inside the images).
"""
import re
import sys
from pathlib import Path

W = Path(__file__).resolve().parents[1]
DRAFT = W / "draft"
MOMENTUM = ("The one exception is small and does not involve the text. Momentum, which uses only Bitcoin's previous "
            "hour, is right slightly more often than a random guess (+1.1 percentage points [+0.2, +2.1]), though its "
            "log loss is no better than guessing one third each. Whatever small predictability there is comes from "
            "prices, not from headlines. <!-- results/ext_btc/ext_bootstrap.csv: momentum skill -->")


def esc(t):
    t = t.replace("\\", "\x00")
    t = t.replace("{", r"\{").replace("}", r"\}")
    t = t.replace("\x00", r"\textbackslash{}")
    for a, b in [("&", r"\&"), ("%", r"\%"), ("$", r"\$"), ("#", r"\#"), ("_", r"\_"), ("~", r"\textasciitilde{}"),
                 ("^", r"\textasciicircum{}")]:
        t = t.replace(a, b)
    t = re.sub(r"(?<![\w}])'([^']+?)'(?!\w)", r"`\1'", t)       # single-quoted phrases (before double quotes)
    t = re.sub(r'"([^"]*)"', r"``\1''", t)                      # double quotes
    t = re.sub(r"(?<![\w.])-(?=\d)", r"\\textminus{}", t)       # minus signs
    t = re.sub(r"(?<=\d)-(?=\d)", "--", t)                      # number ranges, page ranges
    t = re.sub(r"\*\*(.+?)\*\*", r"\\textbf{\1}", t)
    t = re.sub(r"(https?://\S+)", r"\\url{\1}", t)
    return t


def inline(t):
    """Escape a text block, turning <!-- --> into % comment lines."""
    parts = re.split(r"\s*<!--(.*?)-->\s*", t, flags=re.S)
    out = esc(parts[0])
    for i in range(1, len(parts), 2):
        out += "\n% " + " ".join(parts[i].split()) + "\n" + esc(parts[i + 1])
    return out.strip()


def cell(c):
    c = c.strip()
    m = re.match(r"^(.*?)\s*(\[[^\]]+\])$", c)
    if m and m.group(1):
        return r"\makecell{" + esc(m.group(1)) + r"\\ {\scriptsize " + esc(m.group(2)) + "}}"
    return esc(c)


UPRIGHT = {"table7_finetune"}


def table(md_path, number=None):
    lines = Path(md_path).read_text().strip().splitlines()
    title = re.sub(r"\*\*", "", lines[0]).strip()
    if number is not None:
        title = re.sub(r"^Table \w+\.", f"Table {number}.", title)
    rows = [l for l in lines if l.startswith("|") and not re.match(r"^\|[-| ]+\|$", l)]
    note = " ".join(l for l in lines[1:] if l.strip() and not l.startswith("|"))
    cells = [[c for c in r.strip("|").split("|")] for r in rows]
    n = len(cells[0])
    head = " & ".join(r"\makecell{" + esc(c.strip()).replace(": ", r":\\ ") + "}" for c in cells[0])
    body = "\n".join(" & ".join(cell(c) for c in r) + r" \\" for r in cells[1:])
    wide = n > 6 and Path(md_path).stem not in UPRIGHT          # short numeric columns fit upright
    env, width = ("sidewaystable", r"\textheight") if wide else ("table", r"\textwidth")
    return (r"\begin{" + env + "}" + ("[p]" if wide else "[htbp]") + "\n" r"\centering\footnotesize" "\n"
            r"\caption*{" + esc(title) + "}\n"
            r"\resizebox{\ifdim\width>" + width + width + r"\else\width\fi}{!}{%" "\n"
            r"\begin{tabular}{l" + "c" * (n - 1) + "}\n" r"\toprule" "\n" + head + r" \\" "\n" r"\midrule" "\n"
            + body + "\n" r"\bottomrule" "\n" r"\end{tabular}}" "\n"
            r"\par\smallskip\parbox{" + width + r"}{\scriptsize " + esc(note) + "}\n" r"\end{" + env + "}\n")


FIG_WIDTH = {"figure1": 0.62, "figure2": 0.85}


def figure(png):
    w = next((v for k, v in FIG_WIDTH.items() if Path(png).name.startswith(k)), 1.0)
    rel = "../" + str(Path(png).relative_to(W))
    return (r"\begin{figure}[htbp]" "\n" r"\centering" "\n" r"\includegraphics[width=" + str(w) + r"\textwidth]{"
            + rel + "}\n" r"\end{figure}" "\n")


def body(md):
    out, para, items = [], [], []
    def flush():
        if para:
            out.append(inline(" ".join(para)) + "\n"); para.clear()
        if items:
            out.append(r"\begin{itemize}" + "".join("\n\\item " + inline(i) for i in items) + "\n" r"\end{itemize}" "\n")
            items.clear()
    for line in md.splitlines():
        s = line.strip()
        if not s:
            flush(); continue
        m = re.match(r"^\[(Table|Figure) (\w+) here: (?:writeup/)?(.+?)\]$", s)
        if m:
            flush(); out.append(table(W / m.group(3), m.group(2)) if m.group(1) == "Table" else figure(W / m.group(3))); continue
        if s == "[FloatBarrier]":
            flush(); out.append("\\FloatBarrier\n"); continue
        if s.startswith("> "):
            flush(); out.append(r"\begin{quote}\small " + inline(s[2:]) + r"\end{quote}" + "\n"); continue
        if s.startswith("<!--") and s.endswith("-->"):
            flush(); out.append("% " + " ".join(s[4:-3].split()) + "\n"); continue
        m = re.match(r"^(#+)\s+(?:[\d.]+\s+)?(.*)$", s)
        if m:
            flush()
            cmd = {1: "section", 2: "subsection"}.get(len(m.group(1)), "subsubsection")
            star = "*" if m.group(2) in ("Acknowledgments", "References") else ""
            out.append(f"\\{cmd}{star}{{{esc(m.group(2))}}}\n"); continue
        if s.startswith("- "):
            if para: flush()
            items.append(s[2:]); continue
        para.append(s)
    flush()
    return "\n".join(out)


if "--v2" in sys.argv:
    # short paper: one markdown file, writeup/draft/paper_v2.md -> writeup/latex/paper_v2.tex
    front = (DRAFT / "paper_v2.md").read_text()
    OUT_TEX, STRETCH = W / "latex" / "paper_v2.tex", "1.0"
    FIG_WIDTH.update({"figure2": 0.72, "figure3": 0.85, "figure5": 0.64})
    title = front.splitlines()[0].lstrip("# ").strip()
    authors = front.splitlines()[2].strip()
    abstract = front.split("## Abstract", 1)[1].split("# 1.", 1)[0].strip()
    main = "# 1." + front.split("# 1.", 1)[1]
    refs_md, _, app_md = main.split("# References", 1)[1].partition("# Appendix")
    main_body = body(main.split("# References", 1)[0]) + "\n\\FloatBarrier\n"
    APPENDIX = ("\n\\clearpage\n\\appendix\n" + body(app_md.split("\n", 1)[1])) if app_md else ""
else:
    front = (DRAFT / "sections_abstract_1_2_7_8_9_edited.md").read_text()
    p34 = (DRAFT / "sections_3_4_edited.md").read_text()
    p56 = (DRAFT / "sections_5_6_edited.md").read_text()
    OUT_TEX, STRETCH = W / "latex" / "paper.tex", "1.15"
    # momentum sentence after the benchmarks paragraph in 3.2
    lines = p34.splitlines()
    i = next(k for k, l in enumerate(lines) if l.startswith("The benchmarks do no better"))
    if MOMENTUM[:40] not in p34:
        lines[i + 1:i + 1] = ["", MOMENTUM]
    p34 = "\n".join(lines)
    title = front.splitlines()[0].lstrip("# ").strip()
    authors = front.splitlines()[2].strip()
    abstract = front.split("## Abstract", 1)[1].split("# 1.", 1)[0].strip()
    intro_2 = "# 1." + front.split("# 1.", 1)[1].split("# 7.", 1)[0]
    rest = "# 7." + front.split("# 7.", 1)[1]
    refs_md = rest.split("# References", 1)[1]
    rest = rest.split("# References", 1)[0]
    main_body = body(intro_2) + "\n" + body(p34) + "\n" + body(p56) + "\n" + body(rest)
    APPENDIX = ""

refs = []
for para in re.split(r"\n\s*\n", refs_md.strip()):
    para = para.strip()
    if para.startswith("<!--"):
        refs.append("% " + " ".join(para.strip("<!->").split()))
    elif para:
        refs.append(r"\item[] " + inline(para))

tex = r"""\documentclass[11pt]{article}
\usepackage[margin=1in]{geometry}
\usepackage[T1]{fontenc}
\usepackage{lmodern}
\usepackage{microtype}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{makecell}
\usepackage{rotating}
\usepackage{placeins}
\usepackage{caption}
\usepackage{enumitem}
\usepackage[hidelinks]{hyperref}
\usepackage{setspace}
\setstretch{""" + STRETCH + r"""}
\setlength{\parskip}{0.5em}
\setlength{\parindent}{0pt}
\captionsetup{font=small,justification=raggedright,singlelinecheck=false}
\renewcommand{\cellalign}{cc}

% Generated by writeup/latex/build_tex.py from writeup/draft/*.md. Edit the markdown and rerun, or edit this file
% directly once the drafts are frozen. Lines starting with % CHECK are open items.

\title{""" + esc(title) + r"""}
\author{""" + esc(authors).replace(", Business", r"\\ Business") + r"""}
\date{}

\begin{document}
\maketitle

\begin{abstract}
""" + inline(abstract) + r"""
\end{abstract}

""" + main_body + r"""
\section*{References}
\begin{description}[leftmargin=1.5em,labelindent=0pt,itemsep=0.3em]
""" + "\n".join(refs) + r"""
\end{description}
""" + APPENDIX + r"""
\end{document}
"""
OUT_TEX.write_text(tex)
print("wrote", OUT_TEX, "| CHECK lines:", tex.count("% CHECK"))
