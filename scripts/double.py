"""Writes the double-precision twin of `blood-torch` (and of its conformance runner).

Blood has no type aliases, so `torch64` is the same source with f64 in place of f32. Run after every
change to `blood-torch`; `--check` fails if the twin is out of date.
"""
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
MADE = "// Made by scripts/double.py from {}; change that file instead.\n"


def double(text, name):
    # Between these marks, f32 is meant literally.
    parts = re.split(r"(// f32 stays\n.*?// f32 ends\n)", text, flags=re.S)
    for i in range(0, len(parts), 2):
        s = parts[i]
        s = s.replace("real(x: f64) -> f32 { x.to_f32() }", "real(x: f64) -> f64 { x }")
        s = s.replace("wide(x: f32) -> f64 { x.to_f64() }", "wide(x: f64) -> f64 { x }")
        s = s.replace('TYPE_NAME: str = "F32"', 'TYPE_NAME: str = "F64"').replace("width() -> u64 { 4 }", "width() -> u64 { 8 }")
        s = s.replace("(8 * k).to_u32()) & 255", "(8 * k).to_u32()) & 255").replace("sgemm", "dgemm")
        s = re.sub(r"\bf32\b", "f64", s).replace("a.to_f64().to_f32()", "a.to_f64()").replace("real(x)?.to_f32()", "real(x)?").replace("+ 0.1).to_f32()", "+ 0.1)").replace("[x.to_f64() for x in v] }\n/// Cases", "v.to_vec() }\n/// Cases")
        parts[i] = s
    s = "".join(parts)
    s = re.sub(r"\bnamespace torch\b", "namespace torch64", s)
    s = re.sub(r"\btorch\.(?=[A-Z])", "torch64.", s)
    s = s.replace("check_tensor", "check_tensor64").replace("show_tensor", "show_tensor64").replace("replay_tensor", "replay_tensor64")
    s = s.replace("_one_f32", "_one_f64").replace("LOOSE_one_f64: f64 = 1.0", "LOOSE_one_f64: f64 = 0.0")
    return MADE.format(name) + s


def main():
    plan = {}
    for f in sorted((ROOT / "blood-torch").glob("*.blood")):
        if f.name == "package.blood":
            t = f.read_text().replace("`torch`:", "`torch64`: `torch` in double precision:").replace('name: "torch"', 'name: "torch64"')
            plan[ROOT / "blood-torch64" / f.name] = t
        else:
            plan[ROOT / "blood-torch64" / f.name] = double(f.read_text(), "blood-torch/" + f.name)
    f = ROOT / "conformance" / "tensors.blood"
    if f.exists():
        plan[ROOT / "conformance" / "tensors64.blood"] = double(f.read_text(), "conformance/tensors.blood")
    stale = [p for p, t in plan.items() if not p.exists() or p.read_text() != t]
    if "--check" in sys.argv:
        sys.exit("out of date: " + ", ".join(p.name for p in stale) if stale else 0)
    for p in stale:
        p.parent.mkdir(exist_ok=True)
        p.write_text(plan[p])
    print(len(stale), "files written")


main()
