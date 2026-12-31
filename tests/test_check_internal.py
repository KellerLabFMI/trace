import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1] / "tools"))
from check_internal import find, main

# Put together from parts, so that this file passes the check itself.
BAD = {
    "Windows path": "D" + ":\\data\\file.mat",
    "network share": "\\" + "\\server\\share",
    "home folder": "/ho" + "me/someone/data",
    "private network address": "192." + "168.1.20",
    "e-mail address": "someone" + "@example.org",
    "credential": "pass" + "word = 'abcdef123'",
}


def test_every_kind_is_found():
    for kind, text in BAD.items():
        assert find(f"first line\n{text}") == [(2, kind)], kind


def test_ordinary_text_passes():
    for text in ["see https://example.org/a", "ratio 1:2, version 10.1.2", "a / b", "sites 1:5",
                 "actions/checkout@v4", r"a line\nwith an escape", "the token is stored elsewhere"]:
        assert find(text) == [], text


def test_marked_line_passes():
    assert find(BAD["Windows path"] + "  # internal-ok") == []


def test_exit_code(tmp_path):
    (tmp_path / "a.md").write_text("fine")
    assert main(tmp_path) == 0
    (tmp_path / "b.md").write_text(BAD["home folder"])
    assert main(tmp_path) == 1
