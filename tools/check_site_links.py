#!/usr/bin/env python3
"""Check that every link of the built site to itself leads to a file it holds, and to a place that file has.

The Doxygen pages under api/ and the theme's own files are followed to, not read. Sphinx refuses a broken reference of a page; this also reads the home page, a
template Sphinx takes as it is, and the links written in HTML.

Usage:
  python3 tools/check_site_links.py HTML_DIR
  python3 tools/check_site_links.py --self-test
"""
from __future__ import annotations

import sys
import tempfile
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit


class Page(HTMLParser):
    """A page's links, and the names a link may end by."""

    def __init__(self, text: str) -> None:
        super().__init__()
        self.links: list[str] = []
        self.names: set[str] = set()
        self.feed(text)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        given = {name: value for name, value in attrs if value}
        self.names.update(given[key] for key in ("id", "name") if key in given)
        for key in ("href", "src"):
            if key in given:
                self.links.append(given[key])


def problems(site: Path) -> list[str]:
    """Each link that leads nowhere, after the page it is on."""
    pages = {path: Page(path.read_text(encoding="utf-8")) for path in sorted(site.rglob("*.html"))
             if path.relative_to(site).parts[0] not in ("api", "_static")}
    found = []
    for path, page in pages.items():
        for link in page.links:
            parts = urlsplit(link)
            if parts.scheme or parts.netloc:
                continue
            target = (path.parent / unquote(parts.path)).resolve() if parts.path else path
            target = target / "index.html" if target.is_dir() else target
            if not target.exists():
                found.append(f"{path.relative_to(site)}: {link}: no such file")
            elif parts.fragment and target in pages and unquote(parts.fragment) not in pages[target].names:
                found.append(f"{path.relative_to(site)}: {link}: no such place in that page")
    return found


def self_test() -> int:
    other = '<h1 id="here">x</h1>'
    cases = (
        ("links that hold pass", '<a href="b.html#here">b</a><a href="#top">t</a><p id="top"></p><a href="https://example.org/no">e</a>', 0),
        ("a file that is not there fails", '<a href="c.html">c</a>', 1),
        ("a place that is not there fails", '<a href="b.html#gone">b</a>', 1),
        ("a picture that is not there fails", '<img src="_static/none.png">', 1),
    )
    bad = 0
    for label, text, expected in cases:
        with tempfile.TemporaryDirectory() as directory:
            site = Path(directory).resolve()
            (site / "a.html").write_text(text, encoding="utf-8")
            (site / "b.html").write_text(other, encoding="utf-8")
            if len(problems(site)) != expected:
                bad += 1
                print(f"check_site_links --self-test: '{label}' did not hold")
    if bad:
        return 1
    print(f"check_site_links --self-test: {len(cases)} cases as expected")
    return 0


def check(site: Path) -> int:
    if not (site / "index.html").exists():
        print(f"check_site_links: no site at {site}")
        return 1
    found = problems(site.resolve())
    for line in found[:40]:
        print(f"check_site_links: {line}")
    if found:
        print(f"check_site_links: {len(found)} links lead nowhere")
        return 1
    print("check_site_links: OK -- every link of the site to itself holds")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    sys.exit(self_test() if sys.argv[1] == "--self-test" else check(Path(sys.argv[1])))
