"""はじむ v1.5.2 の公開 API を一時ディレクトリでテストする。"""
import pathlib
import subprocess
import sys
import textwrap
import tempfile
ROOT = pathlib.Path(__file__).resolve().parents[1]
RUNTIME = pathlib.Path(sys.argv[1]).resolve()
PLUGIN = pathlib.Path(sys.argv[2]).resolve() if len(sys.argv) > 2 else ROOT / "hajimu_ml.hjp"


def run(cwd, source, expected, *, env=None):
    program = cwd / "regression.jp"
    program.write_text(f'取り込む "{PLUGIN.as_posix()}" として P\n' + textwrap.dedent(source), encoding="utf-8")
    r = subprocess.run([RUNTIME, program], cwd=cwd, env=env,
                       capture_output=True, encoding="utf-8", timeout=60)
    assert not r.returncode and r.stdout.splitlines() == expected, (r.stdout, r.stderr, expected)


with tempfile.TemporaryDirectory() as tmp:
    d = pathlib.Path(tmp)
    run(d, """
    var x = [10000000000000000,10000000000000002]
    var scaled = P["scale_fit"](x)
    var fitted = P["linear_fit"](x,[0,2])
    print(scaled[1])
    print(fitted[0])
    print(P["predict"](fitted,x[1]))
    print(P["r2"](x,[x[0],x[0]]))
    print(P["scale_fit"]([5,5])[1])
    print(P["scale_fit"]([0,0.00000000000000000001])[1]>0)
    P["linear_fit"]([2,2],[0,1])
    print(P["last_error"]()!="")
    print(P["mae"]([1,2],[0,1]))
    print(P["rmse"]([1,2],[0,1]))
    """, ["1", "1", "2", "-1", "1", "真", "真", "1", "1"])
print("PASS public API regressions")
