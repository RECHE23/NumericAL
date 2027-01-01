"""Sphinx configuration for NumericAL's site (docs/site): guides written here, the C++ reference read from Doxygen's
XML through Breathe, the Python reference from the binding's docstrings.

Build with `make docs-site` (or `make docs-site-gate`, every warning fatal). The toolchain is pinned in
docs/requirements.txt and installed into build/.venv-docs by `make docs-venv`, never into the system interpreter.
"""

import re
import struct
import sys
from itertools import groupby
from pathlib import Path

from docutils import nodes
from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import CppLexer, PythonConsoleLexer
from sphinx.util.docutils import SphinxDirective

_HERE = Path(__file__).resolve().parent  # docs/site
_ROOT = _HERE.parent.parent  # repository root

# The Python reference imports the built extension from python/ (make python).
sys.path.insert(0, str(_ROOT / "python"))

project = "NumericAL"
copyright = "2026, René Chenard"
author = "René Chenard"

# Derived from pyproject.toml, the version's single source (make version-check).
_version = re.search(r'(?m)^version\s*=\s*"([0-9]+\.[0-9]+\.[0-9]+)"',
                     (_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
if _version is None:
    raise RuntimeError('docs/site/conf.py: no top-level version = "X.Y.Z" in pyproject.toml')
version = release = _version.group(1)

extensions = [
    "myst_parser",
    "breathe",
    "sphinx_design",
    "sphinx_copybutton",
    "sphinx.ext.autodoc",
    "sphinx.ext.napoleon",
]

napoleon_google_docstring = True
napoleon_numpy_docstring = False
autodoc_member_order = "bysource"

# The home page is index.html, a template of its own (html_additional_pages): Sphinx's root document is another.
root_doc = "contents"
templates_path = ["_templates"]
html_additional_pages = {"index": "landing.html"}
source_suffix = {".rst": "restructuredtext", ".md": "markdown"}
myst_enable_extensions = ["colon_fence", "deflist", "dollarmath"]
myst_heading_anchors = 3
exclude_patterns = ["_build", "Thumbs.db", ".DS_Store"]

breathe_projects = {"numerical": str(_ROOT / "build" / "doc" / "xml")}
breathe_default_project = "numerical"
breathe_default_members = ("members",)

_REPOSITORY = "https://github.com/RECHE23/NumericAL"
html_theme = "pydata_sphinx_theme"
html_title = f"NumericAL {version}"
html_copy_source = False
html_sidebars = {"getting-started": [], "performance": []}  # pages without any under them
html_static_path = ["_static"]
html_baseurl = "https://reche23.github.io/NumericAL/"
html_favicon = "_static/favicon.svg"
html_css_files = ["numerical.css"]
html_show_sourcelink = False
html_theme_options = {
    "github_url": _REPOSITORY,
    "logo": {"text": "Numeric<span>AL</span>", "alt_text": "NumericAL"},
    "navbar_align": "left",
    "show_toc_level": 2,
    "navigation_with_keys": False,
    "footer_start": ["footer-family"],
    "footer_end": [],
}


# -- The home page's figures, examples and menu: read, never written by hand ----------------------------------------------------

_COVERS = (
    ("numpy", "numerical", "guide/tensors", "Tensors, broadcasting, elementary functions, reductions, sorting, <code>einsum</code>"),
    ("numpy.linalg", "numerical.linalg", "guide/linalg", "Linear systems, least squares, eigenvalues, SVD, norms, on stacks of matrices too"),
    ("scipy.linalg", "numerical", "guide/linalg",
     "LU, LDL, Schur and QZ decompositions, banded and Toeplitz solvers, <code>expm</code>, <code>logm</code>, Sylvester and Riccati equations"),
    ("numpy.fft, scipy.fft", "numerical.fft", "reference/python/fft", "FFTs of any length, real and complex, DCT and DST"),
    ("scipy.sparse", "numerical.sparse", "guide/scipy", "CSR, CSC, COO, BSR, DIA, LIL and DOK arrays, <code>.npz</code> files"),
    ("scipy.sparse.linalg", "numerical.sparse.linalg", "guide/scipy",
     "CG, GMRES, MINRES and nine more iterative solvers, sparse LU, <code>eigsh</code>, <code>eigs</code>, <code>svds</code>"),
    ("scipy.integrate", "numerical.integrate", "guide/scipy", "Adaptive quadrature (<code>quad</code>), ODE solvers (<code>solve_ivp</code>), Simpson and Romberg rules"),
    ("scipy.interpolate", "numerical.interpolate", "guide/scipy", "B-splines, cubic and smoothing splines, piecewise polynomials, PCHIP, Akima"),
    ("scipy.differentiate", "numerical.differentiate", "guide/scipy", "Finite-difference derivatives, Jacobians and Hessians"),
)


def _bench_table(machine):
    """The table of BENCHMARKS.md under `machine`: its caption, its header and its rows, each a list of cells."""
    text = (_ROOT / "BENCHMARKS.md").read_text(encoding="utf-8")
    found = re.search(rf"^\*\*{re.escape(machine)}\*\* (.*?)\n\n(\|.*?)\n\n", text, re.S | re.M)
    if found is None:
        raise RuntimeError(f"docs/site/conf.py: BENCHMARKS.md has no table under **{machine}**")
    caption = " ".join(found[1].split())
    lines = [[cell.strip() for cell in line.strip("|").split("|")] for line in found[2].splitlines()]
    return caption, lines[0], lines[2:]


def _machine(machine, name):
    """`machine`'s bars for the home page: the last order's ratios, from the fastest."""
    caption, header, rows = _bench_table(machine)
    library = re.search(r"NumPy ([\d.]+) on ([A-Za-z]+(?: [\d.]+)?)", caption)
    cores, date = re.search(r"(\d+) cores", caption), re.search(r"\d{4}-\d\d-\d\d", caption)
    if header[-1] != "n = 1024" or None in (library, cores, date):
        raise RuntimeError(f"docs/site/conf.py: the table under **{machine}** no longer reads as expected")
    shown = ("matmul", "solve", "lstsq", "inverse", "cholesky", "qr", "eigh", "svd")
    ratios = {row[0]: float(re.search(r"([\d.]+)×", row[-1])[1]) for row in rows}
    bars = [{"name": operation, "ratio": ratios[operation]} for operation in shown]
    return {"name": name, "detail": f"{cores[1]} cores, against NumPy {library[1]} on {library[2]}, {date[0]}",
            "rows": bars}


def _snippets():
    """The home page's examples, highlighted: the files of snippets/, which tools/check_site_examples.py runs."""
    def shown(name, lexer):
        return highlight((_HERE / "snippets" / name).read_text(encoding="utf-8"), lexer, HtmlFormatter(cssclass="highlight"))
    def typed(name):
        """The lines a reader types: a session without its prompts and its answers."""
        text = (_HERE / "snippets" / name).read_text(encoding="utf-8")
        return "".join(line[4:] + "\n" for line in text.splitlines() if line.startswith((">>> ", "... ")))
    return [{"title": "Python", "html": shown("python.pycon", PythonConsoleLexer()), "code": typed("python.pycon")},
            {"title": "As SciPy", "html": shown("scipy.pycon", PythonConsoleLexer()), "code": typed("scipy.pycon")},
            {"title": "C++", "html": shown("first.cpp", CppLexer()), "code": (_HERE / "snippets" / "first.cpp").read_text(encoding="utf-8"),
             "output": (_HERE / "snippets" / "first.out").read_text(encoding="utf-8")}]


def _listing(count=20000, block=256, threads=(1, 2, 4, 8, 16), shown=24):
    """The home page's two tables as landing.js draws them first, for a reader without scripts: the same numbers, the same sums."""
    state, numbers = 1, []

    def following():
        nonlocal state
        state = (state * 1664525 + 1013904223) % 2**32
        return state / 2**32
    for _ in range(count):
        part = following() - 0.35
        numbers.append(part * 2.0 ** (int(27 * following()) - 13))

    def total(values):
        out = 0.0
        for value in values:  # not sum(), which compensates since Python 3.12
            out += value
        return out
    pieces = total([total(numbers[at:at + block]) for at in range(0, count, block)])
    by_thread = [total([total(numbers[t * count // n:(t + 1) * count // n]) for t in range(n)]) for n in threads]

    def place(answer):  # the double's place among the doubles, in order
        bits = struct.unpack(">q", struct.pack(">d", answer))[0]
        return bits if bits >= 0 else -2**63 - bits

    def runs(bits, first):
        parts = (("".join(bit for bit, _ in run), wrong) for wrong, run in groupby(zip(bits, first), lambda pair: pair[0] != pair[1]))
        return "".join(f"<mark>{text}</mark>" if wrong else text for text, wrong in parts)

    def rows(answers):
        written = [f"{struct.unpack('>Q', struct.pack('>d', answer))[0]:064b}" for answer in answers]
        first, out = written[0], ""
        for n, answer, bits in zip(threads, answers, written):
            off = place(answer) - place(answers[0])
            out += (f'<tr><th scope="row">{n}</th><td><span class="sign">{bits[0]}</span><span class="exponent">{bits[1:12]}</span>'
                    f'<span class="lead-bits">{runs(bits[12:-shown], first[12:-shown])}</span>{runs(bits[-shown:], first[-shown:])}</td>'
                    f'<td class="ulp{" off" if off else ""}">{f"{off:+d}".replace("-", "\u2212") if off else 0}</td></tr>')
        return out
    return {"count": f"{count:,}", "by_thread": rows(by_thread), "by_block": rows([pieces] * len(threads)),
            "verdict": f"Five numbers of threads: {len(set(by_thread))} different answers with one piece for each thread, one answer with the same "
                       "pieces for all."}


def _home_links(app, pagename, templatename, context, doctree):
    """The theme's links to the root document lead to the home page: contents.html is no page of the site."""
    pathto = context["pathto"]

    def to_home(name, *args, **kwargs):
        return pathto("index" if name == root_doc else name, *args, **kwargs)
    context["pathto"] = to_home
    context["repository"] = _REPOSITORY
    context["theme_logo_link"] = pathto("index.html", 1)
    if (context.get("prev") or {}).get("link", "").endswith(f"{root_doc}.html"):
        context["prev"] = None


def _landing_context(app, pagename, templatename, context, doctree):
    if pagename != "index":
        return
    menu = re.findall(r"^(\S.*?) <(\S+)>$", (_HERE / "contents.md").read_text(encoding="utf-8"), re.M)
    reference = "".join(page.read_text(encoding="utf-8") for page in (_HERE / "reference" / "python").glob("*.rst"))
    context.update(
        landing_nav=menu, site=html_baseurl, snippets=_snippets(), listing=_listing(),
        public_names=len(re.findall(r"^\.\. auto(?:function|class|exception)::", reference, re.M)),
        covers=[{"from": origin, "take": name, "page": page, "what": what} for origin, name, page, what in _COVERS],
        machines=[_machine("Apple M1 Pro", "Apple M1 Pro"), _machine("Intel i5-8500", "Intel Core i5-8500")])


class BenchTable(SphinxDirective):
    """``{bench-table} MACHINE``: that machine's table of BENCHMARKS.md, under its caption."""

    required_arguments = 1
    final_argument_whitespace = True

    def run(self):
        self.env.note_dependency(str(_ROOT / "BENCHMARKS.md"))
        caption, header, rows = _bench_table(self.arguments[0])
        table = nodes.table(classes=["bench"])
        group = nodes.tgroup(cols=len(header))
        table += group
        group += [nodes.colspec(colwidth=1) for _ in header]

        def line(cells):
            row = nodes.row()
            for cell in cells:
                faster = "**" in cell
                text = nodes.paragraph("", "", (nodes.strong if faster else nodes.inline)("", cell.replace("**", "")))
                row += nodes.entry("", text)
            return row
        group += nodes.thead("", line(header))
        group += nodes.tbody("", *(line(cells) for cells in rows))
        return [nodes.paragraph("", f"{self.arguments[0]} {caption[:-1] if caption.endswith(':') else caption}."), table]


def _root_goes_home(app, exception):
    """The root document's page, which the search may answer with, sends to the home page."""
    if exception is None and app.builder.format == "html":
        (Path(app.outdir) / f"{root_doc}.html").write_text(
            '<!doctype html><html lang="en"><title>NumericAL</title><meta http-equiv="refresh" content="0; url=index.html">'
            '<a href="index.html">The home page</a></html>\n', encoding="utf-8")


def setup(app):
    app.add_directive("bench-table", BenchTable)
    app.connect("html-page-context", _home_links)
    app.connect("build-finished", _root_goes_home)
    app.connect("html-page-context", _landing_context)
