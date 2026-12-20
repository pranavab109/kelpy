import numpy as np, kelpy as k, itertools, sys
np.random.seed(5)
print("sme_available:", k.sme_available())
def T(arr, rg=True): return k.Tensor(list(arr.shape), np.ascontiguousarray(arr,dtype=np.float32).ravel().tolist(), rg)
def arr(t): return np.array(t.data,dtype=np.float32).reshape(t.shape)
def g(t): return np.array(t.grads,dtype=np.float32).reshape(t.shape)
bad=0
def check(sa, sb, ta=False, tb=False):
    """ta/tb: make the operand a transposed view of a (cols x rows) tensor"""
    global bad
    A=np.random.randn(*sa).astype(np.float32); B=np.random.randn(*sb).astype(np.float32)
    a=T(A.swapaxes(-1,-2)).transpose(len(sa)-2,len(sa)-1) if ta else T(A)
    b=T(B.swapaxes(-1,-2)).transpose(len(sb)-2,len(sb)-1) if tb else T(B)
    w=np.random.randn(*(A@B).shape).astype(np.float32)
    c=a@b
    ok=np.allclose(arr(c),A@B,rtol=2e-3,atol=2e-3)
    (c*T(w,False)).sum().backward()
    ra=w@np.swapaxes(B,-1,-2); rb=np.swapaxes(A,-1,-2)@w
    ga=g(a); gb=g(b)
    # grads of a transposed view are returned in the view's logical layout
    ok2=np.allclose(ga,ra,rtol=2e-3,atol=2e-3); ok3=np.allclose(gb,rb,rtol=2e-3,atol=2e-3)
    flag = "" if (ok and ok2 and ok3) else "  <-- FAIL"
    if flag: bad+=1
    print(f"{str(sa):18s}x{str(sb):18s} ta={int(ta)} tb={int(tb)} fwd={ok} dA={ok2} dB={ok3}{flag}")
shapes=[((128,784),(784,256)),((128,256),(256,128)),((128,128),(128,10)),((100,70),(70,33)),((130,200),(200,70)),
        ((17,65),(65,9)),((64,64),(64,64)),((3,40,50),(3,50,70)),((2,2,33,40),(2,2,40,129)),((600,70),(70,200)),
        ((40,1100),(1100,90)),((70,64),(64,1100)),((530,300),(300,130)),((1,300),(300,300))]
for sa,sb in shapes:
    for ta,tb in itertools.product([False,True],[False,True]):
        if (ta or tb) and len(sa)>2 and sa[0]*sa[1]>3: continue
        check(sa,sb,ta,tb)
print("FAILURES:",bad)
# sme off must give identical-quality results
k.set_sme(False); print("sme off ->", k.sme_available()); check((128,784),(784,256)); k.set_sme(True)
