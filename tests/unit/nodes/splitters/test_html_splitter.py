import gc
import sys
import time

import pytest

from dynamiq.components.splitters.html import HTMLHeaderSplitterComponent
from dynamiq.nodes.splitters.html import HTMLHeaderSplitter, HTMLSectionSplitter
from dynamiq.types import Document
from dynamiq.utils.lazy_imports import OptionalDependencyError

pytest.importorskip("bs4")


def test_html_header_splitter_carries_header_path():
    splitter = HTMLHeaderSplitter()
    splitter.init_components()
    text = "<html><body><h1>Title</h1><p>Intro</p><h2>Sub</h2><p>Body</p></body></html>"
    chunks = splitter.execute(splitter.input_schema(documents=[Document(content=text)]))["documents"]
    assert len(chunks) >= 1
    assert any(chunk.metadata.get("h1") == "Title" for chunk in chunks)
    assert any(chunk.metadata.get("h2") == "Sub" for chunk in chunks)


def test_html_header_splitter_clears_custom_metadata_keys_by_header_level():
    splitter = HTMLHeaderSplitter(headers_to_split_on=[("h1", "title"), ("h2", "subtitle")])
    splitter.init_components()
    text = "<html><body><h1>First</h1><h2>Sub</h2><p>A</p><h1>Second</h1><p>B</p></body></html>"

    chunks = splitter.execute(splitter.input_schema(documents=[Document(content=text)]))["documents"]

    second = next(chunk for chunk in chunks if chunk.content == "B")
    assert second.metadata["title"] == "Second"
    assert "subtitle" not in second.metadata


def test_html_section_splitter_applies_xpath_filter():
    pytest.importorskip("lxml")
    splitter = HTMLSectionSplitter(xpath_filter="//main")
    splitter.init_components()
    text = """
    <html>
      <body>
        <aside><h1>Aside</h1><p>Skip me</p></aside>
        <main><h1>Main</h1><p>Keep me</p></main>
      </body>
    </html>
    """

    chunks = splitter.execute(splitter.input_schema(documents=[Document(content=text)]))["documents"]

    assert [chunk.content for chunk in chunks] == ["Keep me"]
    assert chunks[0].metadata["h1"] == "Main"


def test_html_section_splitter_passes_return_each_element_to_component():
    splitter = HTMLSectionSplitter(return_each_element=True)
    splitter.init_components()

    assert splitter.splitter.return_each_element is True


@pytest.mark.parametrize("splitter_class", [HTMLHeaderSplitter, HTMLSectionSplitter])
def test_html_splitters_name_their_extra_without_beautifulsoup(splitter_class, monkeypatch):
    monkeypatch.setitem(sys.modules, "bs4", None)
    splitter = splitter_class()
    splitter.init_components()

    with pytest.raises(OptionalDependencyError, match=rf'{splitter_class.__name__} needs .*"dynamiq\[files\]"'):
        splitter.execute(splitter.input_schema(documents=[Document(content="<h1>Title</h1>")]))


def _split_html(splitter_class, text, **splitter_kwargs):
    splitter = splitter_class(**splitter_kwargs)
    splitter.init_components()
    return splitter.execute(splitter.input_schema(documents=[Document(content=text)]))["documents"]


PAGE_WITH_SCRIPTS = """<!DOCTYPE html><html><head><title>Docs</title><style>body{color:red}</style></head>
<body>
<h1>Billing <small>v2</small></h1>
<p>Refunds are <b>issued</b> within <a href="/x">14 days</a>.</p>
<script>window.dataLayer=[];function gtag(){dataLayer.push(arguments)}</script>
<!-- TODO remove legacy pricing -->
<noscript>Enable JS</noscript>
<template><p>Template row</p></template>
<style>.price{font-weight:bold}</style>
<h2>Price list</h2>
<table><tr><th>Plan</th><th>Price</th></tr><tr><td>Pro</td><td>$20</td></tr></table>
</body></html>"""


@pytest.mark.parametrize("splitter_class", [HTMLHeaderSplitter, HTMLSectionSplitter])
def test_html_splitters_leave_out_scripts_styles_and_comments(splitter_class):
    chunks = _split_html(splitter_class, PAGE_WITH_SCRIPTS)

    joined = "\n".join(chunk.content for chunk in chunks)
    for hidden_text in (
        "dataLayer",
        "color:red",
        "font-weight",
        "TODO remove legacy pricing",
        "Enable JS",
        "Template row",
    ):
        assert hidden_text not in joined
    assert [chunk.content for chunk in chunks] == ["Refunds are issued within 14 days.", "Plan\nPrice\nPro\n$20"]
    assert chunks[0].metadata["h1"] == "Billing v2"
    assert chunks[1].metadata["h2"] == "Price list"


@pytest.mark.parametrize("splitter_class", [HTMLHeaderSplitter, HTMLSectionSplitter])
def test_html_splitters_return_each_block_element_as_one_chunk(splitter_class):
    text = "<h1>T</h1><p>Refunds are <b>issued</b> within 14 days.</p><ul><li>One <em>item</em></li><li>Two</li></ul>"

    chunks = _split_html(splitter_class, text, return_each_element=True)

    assert [chunk.content for chunk in chunks] == ["Refunds are issued within 14 days.", "One item", "Two"]
    assert all(chunk.metadata["h1"] == "T" for chunk in chunks)


@pytest.mark.parametrize("splitter_class", [HTMLHeaderSplitter, HTMLSectionSplitter])
def test_html_splitters_keep_line_breaks(splitter_class):
    text = "<h1>Setup</h1><p>First line<br>Second line</p><pre>pip install dynamiq\n    --upgrade</pre>"

    chunks = _split_html(splitter_class, text)

    assert [chunk.content for chunk in chunks] == ["First line\nSecond line\npip install dynamiq\n    --upgrade"]


def test_html_splitter_leaves_out_many_comments_and_scripts_quickly():
    # Removing each comment or script from the parsed page one by one takes time that grows with the square of their
    # number. Comparing two sizes, rather than one wall-clock time, keeps the test stable on a loaded machine: sixteen
    # times the elements take about sixteen times as long when the time is linear and 256 times when it is quadratic,
    # so the bound of 64 leaves room for noise on either side.
    splitter = HTMLHeaderSplitterComponent()

    def page(count: int) -> str:
        return "<html><body>" + "<!-- c --><script>track()</script><p>x</p>" * count + "</body></html>"

    def best_time(text: str) -> float:
        timings = []
        for _ in range(3):
            started = time.perf_counter()
            splitter.split_text(text)
            timings.append(time.perf_counter() - started)
        return min(timings)

    small, large = page(2_000), page(32_000)
    splitter.split_text(small)  # Warm up imports and caches.

    # A collection pass that lands in one timing and not the other would skew the ratio.
    gc.collect()
    gc.disable()
    try:
        ratio = best_time(large) / best_time(small)
    finally:
        gc.enable()

    assert ratio < 64
    assert splitter.split_text(large)[0]["content"].split("\n") == ["x"] * 32_000
