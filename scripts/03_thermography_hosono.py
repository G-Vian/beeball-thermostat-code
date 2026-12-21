import sys,numpy as np
from PIL import Image,ImageDraw
from scipy import ndimage as nd
im=Image.open(sys.argv[1]).convert("RGB"); a=np.asarray(im).astype(float); H,W,_=a.shape
X={"A":(1,206,1),"B":(222,427,1),"C":(443,648,1),"D":(1,206,167),"E":(222,427,167),"F":(443,648,167)}
top={k:(40. if k=="A" else 45.) for k in X}
def bar(k):
    x0,xb,y0=X[k]; c=a[y0:y0+164,xb-2:xb+3].mean(1)
    d=[i for i in range(12,60) if c[i].min()>140 and c[i,0]>235][0]
    b=[i for i in range(100,160) if c[i,2]-c[i,0]>45][-1]
    return c,d,b
LUT={}
for k in X:
    c,d,b=bar(k); T=top[k]-(top[k]-24)*(np.arange(d,b+1)-d)/(b-d); LUT[k]=(c[d:b+1],T); print(k,"colour bar rows",d,b,"step %.2f K/row"%((top[k]-24)/(b-d)))
def inv(px,k):
    C,T=LUT[k]; f=np.linspace(0,len(T)-1,6*len(T)); g=np.arange(len(T))
    Cf=np.stack([np.interp(f,g,C[:,j]) for j in range(3)],1); Tf=np.interp(f,g,T)
    d2=((px[:,None,:]-Cf[None])**2).sum(2); i=d2.argmin(1); return Tf[i],np.sqrt(d2[np.arange(len(px)),i])
e=[inv(LUT[p][0],q)[0]-LUT[p][1] for p in "BCDEF" for q in "BCDEF" if p!=q]; e=np.concatenate(e); print("method error (bar against bar): mean %.2f  sd %.2f  max %.2f K"%(e.mean(),e.std(),abs(e).max()))
P={"B":[(880,170),(930,147),(1080,147),(1143,215),(1143,268),(1085,322),(950,345),(850,342),(778,310),(790,240)],
   "C":[(1580,168),(1690,147),(1800,165),(1830,230),(1795,300),(1760,385),(1690,390),(1640,380),(1560,320),(1532,255)],
   "D":[(215,700),(290,648),(430,620),(520,668),(585,735),(570,800),(400,850),(285,850),(225,800),(200,740)],
   "E":[(895,712),(985,690),(1062,712),(1100,785),(1060,840),(985,850),(905,832),(882,780)]}
ov=im.resize((W*3,H*3),Image.LANCZOS); dr=ImageDraw.Draw(ov); maps={}
for k,pl in P.items():
    dr.line(pl+[pl[0]],fill=(0,255,120),width=3)
    m=Image.new("L",(W*3,H*3)); ImageDraw.Draw(m).polygon(pl,fill=1); M=np.asarray(m)[1::3,1::3].astype(bool)
    x0,xb,y0=X[k]; Tm=np.full((H,W),np.nan); Rm=np.full((H,W),np.nan)
    yy,xx=np.mgrid[y0:y0+164,x0:xb-5]; t,r=inv(a[yy,xx].reshape(-1,3),k); Tm[yy,xx]=t.reshape(yy.shape); Rm[yy,xx]=r.reshape(yy.shape); maps[k]=Tm
    def st(M):
        ok=M&np.isfinite(Tm)&(Rm<45); v=Tm[ok]; return v,ok.sum()/max(1,M.sum())
    v,f=st(M)
    er=nd.binary_erosion(M,iterations=4); di=nd.binary_dilation(M,iterations=4)
    D=nd.distance_transform_edt(M); core=M&(D>.6*D.max()); rim=M&(D<.25*D.max())
    blob=nd.binary_opening(np.nan_to_num(Tm,nan=0)>31,iterations=2)&nd.binary_dilation(M,iterations=8)
    alt=[st(q)[0].mean() for q in (er,di,blob)]
    sh=[st(np.roll(np.roll(M,i,0),j,1))[0].mean() for i in (-3,0,3) for j in (-3,0,3)]
    print(f"{k}: n={len(v)} used {f:.0%} mean {v.mean():.1f} median {np.median(v):.1f} sd {v.std():.1f} p5-p95 {np.percentile(v,5):.1f}-{np.percentile(v,95):.1f} max {v.max():.1f} saturated(>44.7) {np.mean(v>44.7):.1%} | centre {st(core)[0].mean():.1f} rim {st(rim)[0].mean():.1f} | outline -4px {alt[0]:.1f} +4px {alt[1]:.1f} threshold31 {alt[2]:.1f} shifted {min(sh):.1f}-{max(sh):.1f}")
for k,(cx,cy) in {"E":(940,865),"C":(1600,400),"D":(330,875)}.items():
    q=maps[k][cy//3-2:cy//3+3,cx//3-4:cx//3+5]; print("wood next to the ball",k,"%.1f"%np.nanmean(q))
ov.save(sys.argv[2])
