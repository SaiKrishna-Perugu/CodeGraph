from codegraph.parser import PythonParser, module_name, resolve_relative


def test_module_names():
    assert module_name("pkg/sub/mod.py") == ("pkg.sub.mod", False)
    assert module_name("pkg/__init__.py") == ("pkg", True)
    assert module_name("src/pkg/mod.py") == ("pkg.mod", False)


def test_relative_imports():
    assert resolve_relative("pkg.sub.mod", False, 1, "x") == "pkg.sub.x"
    assert resolve_relative("pkg.sub.mod", False, 2, "x") == "pkg.x"
    assert resolve_relative("pkg.sub", True, 1, "x") == "pkg.sub.x"
    assert resolve_relative("pkg.sub.mod", False, 1, "") == "pkg.sub"


SRC = b'''"""Module doc."""
import os.path
import numpy as np
from .util import helper as h, other
from . import sibling


@decorator(config())
class Child(Base, mixins.Logged, metaclass=Meta):
    """Child doc."""

    def run(self, x: int = default()) -> str:
        self.step()
        h(x)
        os.path.join("a", "b")
        make().chain()

        def nested():
            return np.zeros(3)
        return nested()
'''


def test_extracts_symbols_imports_and_calls():
    pf = PythonParser().parse("pkg/mod.py", SRC)
    by_q = {s.qname: s for s in pf.symbols}
    assert by_q["pkg.mod"].docstring == "Module doc."
    cls = by_q["pkg.mod.Child"]
    assert cls.kind == "class" and cls.docstring == "Child doc."
    assert cls.start_line == 9  # decorated: the class node starts at `class` (line 9), not at the decorator
    run = by_q["pkg.mod.Child.run"]
    assert run.kind == "method"
    assert run.signature == "def run(self, x: int = default()) -> str"
    assert by_q["pkg.mod.Child.run.nested"].kind == "function"

    assert pf.bases["pkg.mod.Child"] == ["Base", "mixins.Logged"]  # metaclass kwarg excluded
    assert pf.imports == {
        "os": "os",
        "np": "numpy",
        "h": "pkg.util.helper",
        "other": "pkg.util.other",
        "sibling": "pkg.sibling",
    }

    calls = {(c.src.rsplit(".", 1)[-1], c.expr) for c in pf.calls}
    assert ("mod", "decorator") in calls and ("mod", "config") in calls  # decorators run in the outer scope
    assert ("Child", "default") in calls  # default values evaluate in the defining (class body) scope
    assert ("run", "self.step") in calls
    assert ("run", "h") in calls
    assert ("run", "os.path.join") in calls
    assert ("run", "make") in calls and ("run", "~.chain") in calls  # dynamic receiver
    assert ("nested", "np.zeros") in calls


def test_survives_syntax_errors_and_deep_nesting():
    deep = b"x = " + b"(" * 3000 + b"1" + b")" * 3000 + b"\ndef ok(:\n    pass\ndef fine():\n    g()\n"
    pf = PythonParser().parse("m.py", deep)
    assert any(s.qname == "m.fine" for s in pf.symbols)
