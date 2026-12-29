"""Optional integration: pass nihongo and the built dataframe plugin paths."""
from pathlib import Path
import subprocess
import sys
import tempfile

root = Path(__file__).resolve().parents[1]
runtime, dataframe = (Path(p).resolve() for p in sys.argv[1:])
source = f"""取り込む "{dataframe.as_posix()}" として D
取り込む "{root.as_posix()}/hajimu_ml.hjp" として M
var raw = D["CSV読込"]("rows.csv")
var typed = D["cast"](D["型変換"](raw,"x","number"),"y","number")
print(D["write_sqlite"](typed,"local.db","samples"))
var t = D["SQLite読込"]("local.db","samples")
var parts = M["train_test_split"](D["行列化"](t,["x"]),D["named_column"](t,"y"),3,27)
var reg = M["ridge_fit"](parts[0],parts[2],0)
var pred = M["一括予測"](reg,parts[1])
print(M["mae"](parts[3],pred)<0.000001)
print(M["決定係数"](parts[3],pred)>0.999999)
"""
with tempfile.TemporaryDirectory(dir=root) as tmp:
    cwd = Path(tmp)
    (cwd / "rows.csv").write_text("x,y\n" + "".join(f"{x},{3*x+7}\n" for x in range(12)), encoding="utf-8")
    program = cwd / "pipeline.jp"
    program.write_text(source, encoding="utf-8")
    r = subprocess.run([runtime, program], cwd=cwd, capture_output=True, encoding="utf-8", timeout=30)
    assert r.returncode == 0 and r.stdout.splitlines() == ["真"] * 3, (r.stdout, r.stderr)
print("PASS CSV -> SQLite -> split -> regression -> held-out MAE/R2")
