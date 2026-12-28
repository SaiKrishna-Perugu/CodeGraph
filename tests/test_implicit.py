"""Implicit calls (`with`, `[]`, `in`, properties…) and the type hints that resolve them."""

import pytest

from codegraph.answer.context import Evidence
from codegraph.answer.verify import SymbolIndex, verify
from codegraph.indexer import index_repo
from codegraph.queries import GraphQueries
from codegraph.store import Store

from conftest import write_repo
from test_incremental import snapshot

LIB = '''
class Headers:
    def __getitem__(self, k): ...
    def __setitem__(self, k, v): ...
    def __delitem__(self, k): ...
    def __contains__(self, k): ...
    def __iter__(self): ...
    def __len__(self): ...
    def __eq__(self, other): ...
    def __truediv__(self, other): ...
    def copy(self) -> "Headers": ...

class Session:
    def __init__(self, headers: Headers):
        self.headers = headers
        self.count = 0
    def __enter__(self): ...
    def __exit__(self, *a): ...
    async def __aenter__(self): ...
    async def __aexit__(self, *a): ...
    @property
    def meta(self) -> Headers: ...
    @meta.setter
    def meta(self, value): ...
    def plain(self): ...

class Child(Session):
    pass

def make() -> Session: ...
async def make_async() -> Session: ...
'''


def edges(tmp_path, body, header="from lib import *\n"):
    repo = write_repo(tmp_path / "r", {"lib.py": LIB, "app.py": header + body})
    with Store(tmp_path / "x.db") as s:
        index_repo(repo, s)
        rows = s.conn.execute("SELECT dst, confidence FROM calls WHERE path = 'app.py' AND dst IS NOT NULL")
        return {(r["dst"].removeprefix("lib."), r["confidence"]) for r in rows}


@pytest.mark.parametrize("body,expected", [
    ("def f(h: Headers):\n    return h['a']", {"Headers.__getitem__"}),
    ("def f(h: Headers):\n    h['a'] = 1", {"Headers.__setitem__"}),
    ("def f(h: Headers):\n    del h['a']", {"Headers.__delitem__"}),
    ("def f(h: Headers):\n    return 'a' not in h", {"Headers.__contains__"}),
    ("def f(h: Headers):\n    return h != 1", {"Headers.__eq__"}),
    ("def f(h: Headers):\n    return h / 1", {"Headers.__truediv__"}),
    ("def f(h: Headers):\n    return len(h)", {"Headers.__len__"}),
    ("def f(h: Headers):\n    if h: pass", {"Headers.__len__"}),
    ("def f(h: Headers):\n    return [x for x in h]", {"Headers.__iter__"}),
    ("def f(h: Headers):\n    for x in h: pass", {"Headers.__iter__"}),
    ("def f(s: Session):\n    with s: pass", {"Session.__enter__", "Session.__exit__"}),
    ("async def f(s: Session):\n    async with s: pass", {"Session.__aenter__", "Session.__aexit__"}),
    ("def f(s: Child):\n    return s.meta", {"Session.meta"}),
    ("def f(s: Session):\n    s.meta = 1", {"Session.meta"}),
    ("def f(s: Session):\n    return s.meta['a']", {"Session.meta", "Headers.__getitem__"}),
    ("def f(s: Child):\n    return s.headers['a']", {"Headers.__getitem__"}),
    # not calls, or receiver unknown: no edge
    ("def f(s: Session):\n    return s.plain", set()),
    ("def f(s: Session):\n    return s.count", set()),
    ("def f(h):\n    return h['a']", set()),
    ("def f(h: 'Headers | Session'):\n    return h['a']", set()),
])
def test_implicit_edges(tmp_path, body, expected):
    assert edges(tmp_path, body) == {(e, "implicit") for e in expected}


@pytest.mark.parametrize("body", [
    "def f():\n    s = make()\n    s.plain()",
    "async def f():\n    s = await make_async()\n    s.plain()",
    "class A:\n    def __init__(self):\n        self.s = Child(None)\n    def f(self):\n        self.s.plain()",
])
def test_types_flow_through_returns_and_attributes(tmp_path, body):
    assert ("Session.plain", "inferred") in edges(tmp_path, body)


def test_a_parameter_or_loop_variable_hides_a_typed_outer_variable(tmp_path):
    got = edges(tmp_path, "h = Headers()\ndef f(h):\n    return h['a']\ndef g(xs):\n    for h in xs:\n        h['a']\n")
    assert not {e for e in got if e[1] == "implicit"}


def test_self_referencing_hints_terminate(tmp_path):
    edges(tmp_path, "def f():\n    a = b\n    b = a\n    return a['x']\nclass A:\n    @property\n    def p(self): return self.p.p\n")


def test_incremental_follows_types_across_files(tmp_path):
    """app.py never mentions types.py: only the return type two files away decides what `x.run()` is."""
    files = {
        "types_.py": "class A:\n    def run(self): ...\nclass B:\n    def run(self): ...\n",
        "factory.py": "from types_ import A, B\ndef make() -> A: ...\n",
        "facade.py": "import factory\ndef get():\n    return 1\nclass F:\n    def __init__(self):\n        self.x = factory.make()\n",
        "app.py": "from facade import F\ndef go(f: F):\n    f.x.run()\n",
    }
    repo = write_repo(tmp_path / "r", files)
    with Store(tmp_path / "inc.db") as inc, Store(tmp_path / "full.db") as full:
        index_repo(repo, inc)
        assert [e.dst for e in GraphQueries(inc).callees("app.go")] == ["types_.A.run"]
        write_repo(repo, {"factory.py": files["factory.py"].replace("-> A", "-> B")})
        index_repo(repo, inc)
        index_repo(repo, full)
        assert [e.dst for e in GraphQueries(inc).callees("app.go")] == ["types_.B.run"]
        assert snapshot(inc) == snapshot(full)


def test_implicit_calls_do_not_change_the_call_site_statistics(tmp_path):
    repo = write_repo(tmp_path / "r", {"lib.py": LIB, "app.py": "from lib import *\ndef f(h: Headers):\n    return h['a'], h.x\n"})
    with Store(tmp_path / "x.db") as s:
        index_repo(repo, s)
        stats = GraphQueries(s).stats()
    assert stats["implicit_edges"] == 1 and stats["call_sites"] == 0


@pytest.mark.parametrize("answer,invalid", [
    ("It is released [E1, C6].", ["C6"]), ("It is released [C6].", ["C6"]), ("It is released [E1; E9].", ["E9"]),
    ("It is released [E1].", []), ("Reads `table[A1]` and table[B2] [E1].", []), ("```\n[C6]\n```\nDone [E1].", []),
])
def test_citations_with_another_letter_are_invalid(tmp_path, answer, invalid):
    with Store(tmp_path / "x.db") as s:
        v = verify(answer, [Evidence("E1", "a.b", "a.py", 1, 2, "source", "x")], SymbolIndex(s))
    assert v.invalid_citations == invalid and v.ok == (not invalid)
