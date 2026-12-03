import re,sys,math
data={}  # (m,gemm) -> {(label,split):us}
for f in sys.argv[1:]:
    for l in open(f):
        mm=re.match(r"\s+m\s+(\d+) (\w+)\s+\|(.*)",l)
        if not mm: continue
        m,g,rest=int(mm[1]),mm[2],mm[3]
        d={}
        for part in rest.split("|"):
            p=part.split()
            if not p: continue
            lab=p[0]
            for s in p[1:]:
                z,t=s.split(":"); d[(lab,int(z))]=float(t)
        data[(m,g)]=d
NK={"qkv":(3072,1024),"wo":(1024,1024),"wi":(5248,1024),"wo_mlp":(1024,2624)}
SH={"32x64":(32,64),"64x64":(64,64),"128x64":(128,64),"128x64w8":(128,64),"128x128":(128,128),"128x128w8":(128,128),"256x128w8":(256,128)}
def rule(m,n,k,sms,eff):
    best=None
    for lab,e in eff.items():
        bm,bn=SH[lab]
        if n%bn: continue
        tiles=(n//bn)*math.ceil(m/bm)
        cost=math.ceil(tiles/sms)*bm*bn/e
        if best is None or cost<best[0]-1e-9: best=(cost,lab)
    return best[1]
effs={
 "E":{"32x64":.7,"64x64":.65,"128x64":.8,"128x128":1.0,"256x128w8":1.05},
 "F":{"32x64":.7,"128x64":.8,"128x128":1.0,"256x128w8":1.05},
 "A":{"32x64":.5,"64x64":.65,"128x64":.8,"128x128":1.0,"256x128w8":1.05},
 "B":{"32x64":.5,"64x64":.65,"128x64w8":.8,"128x128":1.0,"256x128w8":1.05},
 "C":{"32x64":.55,"64x64":.7,"128x64":.8,"128x128":1.0,"256x128w8":1.05},
 "D":{"32x64":.5,"64x64":.65,"128x64":.8,"128x128":1.0},
}
for name,eff in effs.items():
    tot_c=tot_b=0; rows=[]
    for m in sorted({m for m,_ in data}):
        tc=tb=0; picks=[]
        for g,(n,k) in NK.items():
            d=data.get((m,g)); 
            if not d: continue
            lab=rule(m,n,k,16,eff); t=d[(lab,1)]; b=min(d.values())
            tc+=t; tb+=b; picks.append(f"{g}:{lab}{'' if t<=b*1.03 else f'(+{100*(t/b-1):.0f}%)'}")
        rows.append(f"  m {m:5}: chosen {tc:6.0f} best {tb:6.0f} (+{100*(tc/tb-1):4.1f}%)  "+" ".join(picks))
        tot_c+=tc; tot_b+=tb
    print(name, f"total +{100*(tot_c/tot_b-1):.1f}%"); print("\n".join(rows))
