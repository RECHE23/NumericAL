"""Sphinx configuration for NumericAL's site (docs/site): guides written here, the C++ reference read from Doxygen's
XML through Breathe, the Python reference from the binding's docstrings.

Build with `make docs-site` (or `make docs-site-gate`, every warning fatal). The toolchain is pinned in
docs/requirements.txt and installed into build/.venv-docs by `make docs-venv`, never into the system interpreter.
"""

import re
import sys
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
html_css_files = ["numerical.css"]
html_show_sourcelink = False
html_theme_options = {
    "github_url": _REPOSITORY,
    "logo": {"text": "NumericAL"},
    "navbar_align": "left",
    "show_toc_level": 2,
    "navigation_with_keys": False,
    "footer_start": ["copyright"],
    "footer_end": ["sphinx-version"],
}


# -- The home page's figures, examples and menu: read, never written by hand ----------------------------------------------------

_COVERS = (
    ("numpy", "numerical", "guide/tensors", "Tensors, broadcasting, elementary functions, reductions, sorts, <code>einsum</code>"),
    ("numpy.linalg", "numerical.linalg", "guide/linalg", "Systems, least squares, eigenvalues, singular values, norms, on stacks too"),
    ("scipy.linalg", "numerical", "guide/linalg", "LU, Schur and QZ forms, banded solvers, <code>expm</code>, <code>logm</code>, matrix equations"),
    ("numpy.fft, scipy.fft", "numerical.fft", "reference/python/fft", "Transforms of any length, the cosine and sine ones among them"),
    ("scipy.sparse", "numerical.sparse", "guide/scipy", "Arrays by rows, columns, blocks and diagonals, and <code>.npz</code> files"),
    ("scipy.sparse.linalg", "numerical.sparse.linalg", "guide/scipy",
     "Iterative solvers, sparse LU, <code>eigsh</code>, <code>eigs</code>, <code>svds</code>, <code>expm_multiply</code>"),
    ("scipy.integrate", "numerical.integrate", "guide/scipy", "<code>quad</code>, <code>solve_ivp</code>, the rules over samples"),
    ("scipy.interpolate", "numerical.interpolate", "guide/scipy", "Piecewise polynomials, B-splines, cubic and smoothing splines, PCHIP, Akima"),
    ("scipy.differentiate", "numerical.differentiate", "guide/scipy", "Derivatives, Jacobians and Hessians of a function, by differences"),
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
    shown = ("matmul", "solve", "inverse", "cholesky", "qr", "eigh", "svd", "lstsq")
    ratios = {row[0]: float(re.search(r"([\d.]+)×", row[-1])[1]) for row in rows}
    bars = [{"name": operation, "ratio": ratios[operation]} for operation in shown]
    return {"name": name, "detail": f"{cores[1]} cores, against NumPy {library[1]} on {library[2]}, {date[0]}",
            "rows": sorted(bars, key=lambda bar: bar["ratio"])}


def _snippets():
    """The home page's examples, highlighted: the files of snippets/, which tools/check_site_examples.py runs."""
    def shown(name, lexer):
        return highlight((_HERE / "snippets" / name).read_text(encoding="utf-8"), lexer, HtmlFormatter(cssclass="highlight"))
    return [{"title": "Python", "html": shown("python.pycon", PythonConsoleLexer())},
            {"title": "As SciPy", "html": shown("scipy.pycon", PythonConsoleLexer())},
            {"title": "C++", "html": shown("first.cpp", CppLexer()), "output": (_HERE / "snippets" / "first.out").read_text(encoding="utf-8")}]


def _home_links(app, pagename, templatename, context, doctree):
    """The theme's links to the root document lead to the home page: contents.html is no page of the site."""
    pathto = context["pathto"]

    def to_home(name, *args, **kwargs):
        return pathto("index" if name == root_doc else name, *args, **kwargs)
    context["pathto"] = to_home
    context["theme_logo_link"] = pathto("index.html", 1)
    if (context.get("prev") or {}).get("link", "").endswith(f"{root_doc}.html"):
        context["prev"] = None


def _landing_context(app, pagename, templatename, context, doctree):
    if pagename != "index":
        return
    menu = re.findall(r"^(\S.*?) <(\S+)>$", (_HERE / "contents.md").read_text(encoding="utf-8"), re.M)
    reference = "".join(page.read_text(encoding="utf-8") for page in (_HERE / "reference" / "python").glob("*.rst"))
    context.update(
        landing_nav=menu, repository=_REPOSITORY, snippets=_snippets(),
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
