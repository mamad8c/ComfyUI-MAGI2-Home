"""'MAGI-2 Home Run Together' puts a Seat in the place of a Session, and its own setup in the place of the session's. Both have everything that the rest of the code asks them for.
python tests/test_seat.py, without a card, without PyTorch and without ComfyUI"""
import ast
import os

ENGINE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "engine")
ELSEWHERE = {"notes", "plan"}                    # _open() asks for notes only after hasattr(), and for plan only with layers from the SSD, which Run Together has none of


def tree(name):
    with open(os.path.join(ENGINE, name + ".py"), encoding="utf-8") as f:
        return ast.parse(f.read())


def asked(node, name):
    """{attribute: line} that this code reads of the variable with this name."""
    return {n.attr: n.lineno for n in ast.walk(node) if isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Load) and isinstance(n.value, ast.Name) and n.value.id == name}


def given(node, name):
    """Attributes that this code sets on the variable with this name."""
    return {n.attr for n in ast.walk(node) if isinstance(n, ast.Attribute) and isinstance(n.ctx, ast.Store) and isinstance(n.value, ast.Name) and n.value.id == name}


def one(node, kind, name):
    return next(n for n in ast.walk(node) if isinstance(n, kind) and n.name == name)


official, together, session = tree("official"), tree("together"), tree("session")

# what the sampler reads of a session: all of it stands in Seat too
seat = one(together, ast.ClassDef, "Seat")
has = {n.name for n in seat.body if isinstance(n, ast.FunctionDef)} | {t.id for n in seat.body if isinstance(n, ast.Assign) for x in n.targets for t in ast.walk(x) if isinstance(t, ast.Name)} | given(seat, "self")
runs = [f for f in ast.walk(official) if isinstance(f, ast.FunctionDef) and "run" in asked(f, "session")]          # the functions that sample; prepare() is for the reading ahead, which a Seat never does
assert runs, "nothing in official.py runs a session any more: this test looks in the wrong place"
missing = {name: line for f in runs for name, line in asked(f, "session").items() if name not in has}
assert not missing, f"engine/official.py reads these of a session, and Seat in engine/together.py does not have them: {missing}"

# what opening the loader reads of the setup: _setup() gives all of it
functions, seen, todo = {f.name: f for f in ast.walk(session) if isinstance(f, ast.FunctionDef)}, {}, ["_open"]
while todo:
    name = todo.pop()
    if name in seen:
        continue
    seen[name] = asked(functions[name], "c")
    for n in ast.walk(functions[name]):
        if isinstance(n, ast.Call) and any(isinstance(a, ast.Name) and a.id == "c" for a in n.args):
            called = n.func.attr if isinstance(n.func, ast.Attribute) else getattr(n.func, "id", None)
            todo += [called] if called in functions else []
setup = one(together, ast.FunctionDef, "_setup")
has = given(setup, "c") | {k.arg for n in ast.walk(setup) if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "SimpleNamespace" for k in n.keywords}
missing = {name: f"session.py:{line}" for f, names in seen.items() for name, line in names.items() if name not in has | ELSEWHERE}
assert not missing, f"These are read of the setup when the loader opens, and _setup() in engine/together.py does not set them: {missing}"
print(f"Seat has all that {len(runs)} sampling function{'s' if len(runs) > 1 else ''} read of a session, and the setup all that {', '.join(sorted(seen))} read")
