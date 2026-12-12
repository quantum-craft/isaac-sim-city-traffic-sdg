"""Offline test of the traffic logic in traffic_behavior.py, no Isaac Sim needed.

Stubs out omni/pxr, spawns the same 80 cars and 120 pedestrians as build_city.py and
integrates them kinematically for 240 s at the same fixed 1/60 s step. Checks that
traffic keeps flowing, cars stay on the roads and do not overlap.

    python offline_traffic_test.py
"""
import sys, types, math, random, importlib.util
import numpy as np
# --- stubs for omni / pxr
def mod(name, **kw):
    m = types.ModuleType(name); m.__dict__.update(kw); sys.modules[name] = m; return m
mod('carb', log_warn=lambda *a: None)
omni = mod('omni'); physx = mod('omni.physx'); omni.physx = physx
mod('omni.behavior'); mod('omni.behavior.scripting')
class BS:
    def __init__(self, *a): self.on_init()
mod('omni.behavior.scripting.core', BehaviorScript=BS)
class _G:
    class Vec3f:
        def __init__(self,*a): pass
mod('pxr', Gf=_G, Sdf=types.SimpleNamespace(ChangeBlock=lambda: __import__('contextlib').nullcontext()), Vt=types.SimpleNamespace(Vec3fArray=lambda x: x))
spec = importlib.util.spec_from_file_location('tb', __import__('os').path.join(__import__('os').path.dirname(__import__('os').path.abspath(__file__)), 'traffic_behavior.py'))
tb = importlib.util.module_from_spec(spec); spec.loader.exec_module(tb)

# --- replicate builder spawn
G,S,RW,LO,SW = 5,55.0,8.0,1.9,3.0
rng = random.Random(7); O = -(G-1)*S/2
nxy = lambda i,j: (O+i*S, O+j*S)
lanes=[(i,j,i+di,j+dj) for i in range(G) for j in range(G) for di,dj in ((1,0),(-1,0),(0,1),(0,-1)) if 0<=i+di<G and 0<=j+dj<G]
rng.shuffle(lanes)
b = tb.TrafficBehavior()
b.G,b.S,b.RW,b.LO,b.SW = G,S,RW,LO,SW; b.C=RW/2+SW/2; b.O=O
b.rng=random.Random(7); b._nodes=[(i,j) for i in range(G) for j in range(G)]
b._offset={n:b.rng.uniform(0,tb.CYCLE) for n in b._nodes}; b._t=0.0; b._lamps={}; b._lamp_state={}
b._steps=0; b._contacts=set(); b._contact_events={'car_car':0,'car_person':0}
cars=[]; P=[]; Y=[]
for k in range(80):
    ai,aj,bi,bj = lanes[k%len(lanes)]
    ax,ay=nxy(ai,aj); bx,by=nxy(bi,bj); dx,dy=(bx-ax)/S,(by-ay)/S; rx,ry=dy,-dx
    along=8.0+rng.uniform(0.1,0.9)*(S-20.0)
    P.append([ax+dx*along+rx*LO, ay+dy*along+ry*LO]); Y.append(math.atan2(dy,dx))
    c={"path":f"c{k}","edge":((ai,aj),(bi,bj)),"wps":[],"v":0.0,"stuck":0.0,"ghost":0.0}
    b._extend_route(c); b._extend_route(c); cars.append(c)
b._cars=cars
peds=[]; Q=[]
C=b.C
seg=[]
for i in range(G):
    for j in range(G):
        for sx in (-1,1):
            for sy in (-1,1):
                if sx==1 and i+1<G: seg.append(((i,j,1,sy),(i+1,j,-1,sy)))
                if sy==1 and j+1<G: seg.append(((i,j,sx,1),(i,j+1,sx,-1)))
for k in range(120):
    c0,c1=rng.choice(seg)
    if rng.random()<0.5: c0,c1=c1,c0
    p0=np.array(nxy(c0[0],c0[1]))+np.array([c0[2]*C,c0[3]*C]); p1=np.array(nxy(c1[0],c1[1]))+np.array([c1[2]*C,c1[3]*C])
    t=rng.uniform(.05,.95); Q.append(list(p0+(p1-p0)*t))
    peds.append({"path":f"p{k}","prev":c0,"target":c1,"cross":None,"jit":b.rng.uniform(-.6,.6),"v":b.rng.uniform(.9,1.6)})
b._peds=peds
P=np.array(P); Y=np.array(Y); Q=np.array(Q)
V=np.zeros((80,6)); VP=np.zeros((120,6))
dt=1/60; T=240
dist_travel=np.zeros(80); minsep=[]; maxlat=0; crossings=0
for step in range(int(T/dt)):
    b._t += dt; b._steps += 1
    tf=np.zeros((80,7)); tf[:,:2]=P; tf[:,5]=np.sin(Y/2); tf[:,6]=np.cos(Y/2)
    ptf=np.zeros((120,7)); ptf[:,:2]=Q; ptf[:,6]=1
    nv=b._step_cars(tf,V,ptf,dt); npv=b._step_peds(ptf,VP)
    P+=nv[:,:2]*dt; Y+=nv[:,5]*dt; dist_travel+=np.hypot(nv[:,0],nv[:,1])*dt
    Q+=npv[:,:2]*dt; V=nv.astype(float); VP=npv.astype(float)
    if step%60==0:
        d=np.hypot(*(P[:,None,:]-P[None,:,:]).transpose(2,0,1)); np.fill_diagonal(d,1e9); minsep.append(d.min())
        dp=np.hypot(*(P[:,None,:]-Q[None,:,:]).transpose(2,0,1)); 
print("mean dist per car (m) in", T,"s:", dist_travel.mean().round(1), " min:", dist_travel.min().round(1), " max:", dist_travel.max().round(1))
print("cars travelled < 50 m:", int((dist_travel<50).sum()))
print("min car-car centre separation over time (m):", np.round(np.percentile(minsep,[0,10,50]),2))
# off-road check: distance from nearest road centreline
def offroad(p):
    gx=(p[:,0]-O)/S; gy=(p[:,1]-O)/S
    dxl=np.abs(p[:,0]-(O+np.round(gx).clip(0,G-1)*S)); dyl=np.abs(p[:,1]-(O+np.round(gy).clip(0,G-1)*S))
    return np.minimum(dxl,dyl)
print("max car distance from nearest road centreline (m):", offroad(P).max().round(2))
print("cars outside grid:", int(((P<O-10)|(P>-O+10)).any(1).sum()))
print("ped speed mean:", np.hypot(VP[:,0],VP[:,1]).mean().round(2), " peds waiting:", sum(1 for p in peds if p.get('waiting')))
print("ghosts used:", sum(1 for c in cars if c['ghost']>0))
print("contact events (approx. box overlap, new pairs):", b._contact_events)
