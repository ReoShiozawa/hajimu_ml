"""Independent high-precision oracle for finite errors, including subnormals."""
from decimal import Decimal, localcontext
import json
import math
import pathlib
import random
import subprocess
import sys
import tempfile

root=pathlib.Path(__file__).resolve().parents[1]
runtime=pathlib.Path(sys.argv[1]).resolve()
plugin=pathlib.Path(sys.argv[2]).resolve() if len(sys.argv)>2 else root/"hajimu_ml.hjp"
tiny=math.ulp(0.0)
hi=float.fromhex("0x1.fffffffffffffp1023")
q=lambda x:json.dumps(x,ensure_ascii=False,allow_nan=False)
# Nothing from a trained model, real dataset, or clinical/CAD task.
tables=[
    ([tiny]*4,[0.]*4),
    ([-tiny]*17,[tiny]*17),
    ([tiny,0.],[0.,0.]),
    ([tiny]*9,[0.]*9),
    ([hi,0.,0.,0.],[-hi,0.,0.,0.]),
    ([hi,0.],[-hi,0.]),
    ([hi],[-hi]),
    ([hi]*8,[hi]*8),
    ([hi]*3,[0.]*3),
    ([hi]*37,[0.]*37),
    ([tiny],[0.]),
    ([1.,2.,3.],[0.,1.,3.]),
    ([1e308,1e-308,0.],[-1e308,-1e-308,0.]),
    ([tiny,tiny,1e-306],[0.,0.,0.]),
    ([1e16,1e16+2.],[1e16,1e16]),
    ([hi,-hi,0.,0.,0.],[-hi,hi,0.,0.,0.]),
]
rng=random.Random(70102)
def val():
    e=rng.randint(-1073,1023)
    return math.ldexp(rng.uniform(-1.,1.),e)
for _ in range(256):
    n=rng.randint(1,48)
    x=[val() for i in range(n)]
    y=[x[i] if rng.randrange(4)==0 else val() for i in range(n)]
    tables.append((x,y))
# Decimal exact conversion from the binary inputs, not their displayed decimals.
def expected(x,y,squared):
    with localcontext() as c:
        c.prec=2400
        delta=[abs(Decimal.from_float(a)-Decimal.from_float(b)) for a,b in zip(x,y)]
        result=sum((v*v if squared else v for v in delta),Decimal(0))/len(delta)
        if squared: result=result.sqrt()
        return float(result)

source=[f'取り込む {q(str(plugin))} として P']
checks=0
for x,y in tables:
    for name,squared in (("mae",False),("rmse",True)):
        want=expected(x,y,squared)
        expr=f'P["{name}"]({q(x)},{q(y)})'
        source.append(f'変数 got_{checks}={expr}')
        if not math.isfinite(want):
            source.append(f'表示(is_null(got_{checks}))')
        elif want==0:
            source.append(f'表示(got_{checks}==0)')
        elif want<1e-307:
            # At the very bottom of the floating point range, permit at most
            # one representable unit, but separately check the exact all-tiny cases.
            if x==[tiny]*4 or x==[tiny]*9:
                source.append(f'表示(got_{checks}=={q(want)})')
            else:
                source.append(f'表示(abs(got_{checks}-{q(want)})<={q(math.ulp(want))})')
        else:
            source.append(f'表示(abs(got_{checks}/{q(want)}-1)<5e-14)')
        checks+=1
source+=['表示(P["transform"]([1e308],[-1e308,1e308])[0]==2)',
         '表示(P["transform"]([-1e308],[1e308,1e308])[0]==-2)',
         '表示(P["transform"]([0,10],[5,5])[1]==1)',
         '表示(is_null(P["transform"]([1e308],[-1e308,1])))',
         '表示(is_null(P["mae"]([],[])))',
         '表示(is_null(P["rmse"]([1],[1,2])))']
checks+=6
with tempfile.TemporaryDirectory() as td:
    path=pathlib.Path(td)/"range.jp"
    path.write_text("\n".join(source)+"\n",encoding="utf-8")
    result=subprocess.run([runtime,path],cwd=td,capture_output=True,text=True,timeout=30)
    assert result.returncode==0,(result.stdout,result.stderr)
    lines=result.stdout.splitlines()
    bad=[i for i,value in enumerate(lines) if value!="真"]
    assert len(lines)==checks and not bad,(checks,len(lines),bad,result.stderr)
print(f"PASS {checks} finite-range MAE/RMSE/transform checks vs independent Decimal oracle")
