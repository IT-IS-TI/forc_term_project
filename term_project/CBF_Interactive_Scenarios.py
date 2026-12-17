from dataclasses import dataclass, replace
from itertools import combinations
from math import nan
import numpy as np
from scipy.optimize import minimize
from scipy.integrate import trapezoid
MODES = ["Nominal","CBF-QP","R-CBF-QP","H-CBF-QP"]
COLORS = dict(zip(MODES,["#c2413b","#b7791f","#2563a6","#18845b"]))

@dataclass(frozen=True)
class Config:
    dt: float=.05
    T: float=18.
    kp: float=1.
    wheel_radius: float=.06
    track: float=.30
    wheel_max: float=25.
    ell: float=.20
    body_length: float=.34
    body_width: float=.36
    a1: float=2.
    a2: float=.8
    weight: float=4.
    guard: float=.04
    slope: float=.15
    soft: float=1.05
    wall_base: float=-1.55
    wall_speed: float=.70
    wall_start: float=1.
    wall_peak: float=4.5
    wall_end: float=8.
    start: tuple=(0.,.2,0.)
    goal: tuple=(7.,.2)
    @property
    def radius(self):return np.hypot(self.body_length,self.body_width)/2
    @property
    def margin(self):return self.radius+self.ell

def wall(t,c):
    if t<c.wall_start: return c.wall_base,0.
    if t<c.wall_peak: return c.wall_base+c.wall_speed*(t-c.wall_start),c.wall_speed
    if t<c.wall_end: return c.wall_base+c.wall_speed*(c.wall_peak-c.wall_start)*(c.wall_end-t)/(c.wall_end-c.wall_peak),-c.wall_speed*(c.wall_peak-c.wall_start)/(c.wall_end-c.wall_peak)
    return c.wall_base,0.

def point(z,c): return z[:2]+c.ell*np.array([np.cos(z[2]),np.sin(z[2])])
def J(z,c):
    co,si=np.cos(z[2]),np.sin(z[2]);return np.array([[co,-c.ell*si],[si,c.ell*co]])
def wheels(c):return np.array([[1.,-c.track/2],[1.,c.track/2]])/c.wheel_radius

def barriers(z,t,c):
    s,sd=wall(t,c); q=point(z,c); norm=np.hypot(c.slope,1.); A=np.array([[-c.slope,1.],[0.,-1.]]) ; A[0]/=norm
    h=A@q+np.array([-s/norm,c.soft])-c.margin; ht=np.array([-sd/norm,0.]); b=-np.array([c.a1,c.a2])*h-ht+np.array([c.guard,0.])
    return h,A,b,ht

def bounds(z,c):
    # w=J u, wheel speeds W inv(J) w
    inv=np.linalg.inv(J(z,c)); W=wheels(c)@inv
    return np.vstack([W,-W]),np.full(4,-c.wheel_max)

def nominal(z,c):
    B,d=bounds(z,c); raw=c.kp*(np.array(c.goal)-z[:2]);return project_qp(raw,B,d)


C=Config()

def project_qp(center,A,b,H=None):
    A=np.asarray(A,float).reshape(-1,2); b=np.asarray(b,float); center=np.asarray(center,float)
    H=np.eye(2) if H is None else H
    if np.all(A@center>=b-1e-8): return center.copy()
    inv=np.linalg.inv(H); candidates=[]
    for a,z in zip(A,b):
        d=inv@a; denom=a@d
        if denom>1e-12: candidates.append(center+d*(z-a@center)/denom)
    for i,j in combinations(range(len(b)),2):
        M=A[[i,j]]; det=M[0,0]*M[1,1]-M[0,1]*M[1,0]
        if abs(det)>1e-12:
            candidates.append(np.array([(b[i]*M[1,1]-b[j]*M[0,1])/det,(M[0,0]*b[j]-M[1,0]*b[i])/det]))
    if not candidates:return None
    X=np.asarray(candidates); X=X[np.all(X@A.T>=b-1e-8,axis=1)]
    if not len(X):return None
    D=X-center; return X[np.argmin(np.einsum('ni,ij,nj->n',D,H,D))]
def advance(z,u,t):
    v,om=u; theta=z[2]; d=om*t; length=v*t*np.sinc(d/(2*np.pi)); return z+np.array([length*np.cos(theta+d/2),length*np.sin(theta+d/2),d])

@dataclass(frozen=True)
class Obstacle:
    x: float
    y: float
    radius: float
    kind: str  # 'red' = hard, 'orange' = soft

    @property
    def center(self):
        return np.array([self.x, self.y], dtype=float)


def circle_constraints(z, obstacles, c):
    """h = distance from look-ahead point to circle minus conservative margin."""
    q = point(z, c)
    rows = {'red': [], 'orange': []}
    for ob in obstacles:
        d = q - ob.center
        norm = np.linalg.norm(d)
        # At the exact center the distance is nondifferentiable. A fixed
        # outward direction is a local recovery convention, not a CBF proof.
        a = d / norm if norm > 1e-10 else np.array([0., 1.])
        h = norm - ob.radius - c.margin
        alpha = c.a1 if ob.kind == 'red' else c.a2
        rows[ob.kind].append((a, -alpha * h, h))
    def unpack(items):
        return (np.asarray([r[0] for r in items], float).reshape(-1, 2),
                np.asarray([r[1] for r in items], float),
                np.asarray([r[2] for r in items], float))
    return unpack(rows['red']), unpack(rows['orange'])


def interactive_controller(mode, z, goal, obstacles, c):
    """Return look-ahead velocity, relaxation magnitude, and solver status."""
    B, d = bounds(z, c)
    w_nom = project_qp(c.kp * (np.asarray(goal) - z[:2]), B, d)
    if mode == 'Nominal':
        return w_nom, 0., 'ok'
    (Ar, br, _), (Ao, bo, _) = circle_constraints(z, obstacles, c)
    hard, rhs = np.vstack([B, Ar]), np.r_[d, br]
    feasible = project_qp(w_nom, hard, rhs)
    if feasible is None:
        return None, np.nan, 'Hard QP infeasible'
    if mode == 'CBF-QP':
        w = project_qp(w_nom, np.vstack([hard, Ao]), np.r_[rhs, bo])
        return w, 0., 'ok' if w is not None else 'Strict QP infeasible'
    if not len(bo):
        return feasible, 0., 'ok'
    lam = c.weight
    if mode == 'R-CBF-QP':
        # Eliminate every nonnegative slack: delta_i = max(0, b_i-a_i w).
        # The resulting objective is convex and continuously differentiable.
        def objective(w):
            v = np.maximum(0., bo - Ao @ w)
            return np.dot(w-w_nom,w-w_nom) + lam*np.dot(v,v)
        def jac(w):
            return 2*(w-w_nom) - 2*lam*Ao.T @ np.maximum(0., bo-Ao@w)
        if len(bo) == 1:
            a, b = Ao[0], bo[0]
            H = np.eye(2)+lam*np.outer(a,a)
            u0 = project_qp(w_nom,np.vstack([hard,a]),np.r_[rhs,b])
            u1 = project_qp(np.linalg.solve(H,w_nom+lam*b*a),
                            np.vstack([hard,-a]),np.r_[rhs,-b],H)
            w = min([u for u in (u0,u1) if u is not None],key=objective)
        else:
            sol = minimize(objective, feasible, jac=jac, method='SLSQP',
                           constraints=[{'type':'ineq','fun':lambda w:hard@w-rhs,
                                         'jac':lambda w:hard}],
                           options={'ftol':1e-10,'maxiter':80})
            if not sol.success or np.min(hard@sol.x-rhs)<-1e-7:
                return None,np.nan,'Relaxed solver failed'
            w = sol.x
        return w, float(np.linalg.norm(np.maximum(0.,bo-Ao@w))), 'ok'
    if mode == 'H-CBF-QP':
        # Lee eq. (7), (12) for one orange obstacle. For several orange
        # obstacles, use equal-priority independent references (implicit sum).
        targets = []
        for a,b in zip(Ao,bo):
            ref = project_qp(w_nom,np.vstack([B,a]),np.r_[d,b])
            if ref is None:
                return None,np.nan,'Orange reference infeasible'
            targets.append(a@ref)
        targets = np.asarray(targets)
        H = np.eye(2)+lam*Ao.T@Ao
        w = project_qp(np.linalg.solve(H,w_nom+lam*Ao.T@targets),hard,rhs,H)
        if w is None:
            return None,np.nan,'Hard QP infeasible'
        return w,float(np.linalg.norm(targets-Ao@w)),'ok'
    raise ValueError(mode)


def circle_body_clearance(z, ob, c):
    """Signed distance from a circle to the oriented rectangular footprint."""
    d = ob.center-z[:2]; co,si=np.cos(z[2]),np.sin(z[2])
    local = np.array([co*d[0]+si*d[1],-si*d[0]+co*d[1]])
    q = np.abs(local)-np.array([c.body_length,c.body_width])/2
    return float(np.linalg.norm(np.maximum(q,0.))+min(max(q),0.)-ob.radius)


# Insert before class LiveSimulation (or in a notebook cell before it).
import heapq
import json
import math
import argparse
from pathlib import Path

ARENA = (-1., 9., -3., 3.)


def astar_path(start, goal, obstacles, c, resolution=.15):
    """Plan the look-ahead point q around red obstacles only."""
    start, goal = np.asarray(start, float), np.asarray(goal, float)
    xmin, xmax, ymin, ymax = ARENA
    red = [o for o in obstacles if o.kind == 'red']
    centers = np.array([o.center for o in red], float).reshape(-1, 2)
    radii = np.array([o.radius + c.margin for o in red], float)
    # Keep a buffer where possible; reduce only the extra buffer if an
    # endpoint is already close to the CBF boundary.
    if len(red):
        clearance = min(np.min(np.linalg.norm(centers-start, axis=1)-radii),
                        np.min(np.linalg.norm(centers-goal, axis=1)-radii))
        if clearance < -1e-8:
            return None
        buffer = min(.12, max(0., clearance*.5))
    else:
        buffer = .12
    if not all(xmin <= p[0] <= xmax and ymin <= p[1] <= ymax for p in (start,goal)):
        return None
    xs = np.linspace(xmin, xmax, int(np.ceil((xmax-xmin)/resolution))+1)
    ys = np.linspace(ymin, ymax, int(np.ceil((ymax-ymin)/resolution))+1)
    X,Y = np.meshgrid(xs,ys,indexing='ij')
    grid = np.stack((X,Y), axis=-1)
    nx,ny = X.shape
    neighbors = [(i,j) for i in (-1,0,1) for j in (-1,0,1) if i or j]

    def search(extra):
        R = radii + extra
        def clear(a,b):
            if not len(R): return True
            d=b-a; dd=d@d
            t=np.clip((centers-a)@d/dd,0.,1.) if dd>1e-14 else np.zeros(len(R))
            return bool(np.all(np.linalg.norm(centers-(a+t[:,None]*d),axis=1)>=R-1e-9))
        if clear(start,goal): return [start.copy(),goal.copy()]
        free = np.ones((nx,ny),bool)
        for center,r in zip(centers,R):
            free &= np.linalg.norm(grid-center,axis=-1)>=r-1e-9
        # Connect exact endpoints to nearby visible grid vertices.
        def links(p):
            dist=np.linalg.norm(grid-p,axis=-1)
            ids=np.argwhere(free & (dist<=3*resolution))
            return {tuple(idx):float(dist[tuple(idx)]) for idx in ids if clear(p,grid[tuple(idx)])}
        S,G=links(start),links(goal)
        if not S or not G: return None
        cost=dict(S); parent={k:None for k in S}
        queue=[(v+np.linalg.norm(grid[k]-goal),v,k) for k,v in S.items()]
        heapq.heapify(queue); best=np.inf; end=None
        while queue:
            f,g,k=heapq.heappop(queue)
            if f>=best: break
            if g>cost[k]+1e-10: continue
            if k in G and g+G[k]<best: best=g+G[k];end=k
            for di,dj in neighbors:
                n=(k[0]+di,k[1]+dj)
                if not (0<=n[0]<nx and 0<=n[1]<ny and free[n]): continue
                if not clear(grid[k],grid[n]): continue
                ng=g+np.linalg.norm(grid[n]-grid[k])
                if ng+1e-10<cost.get(n,np.inf):
                    cost[n]=ng;parent[n]=k
                    heapq.heappush(queue,(ng+np.linalg.norm(grid[n]-goal),ng,n))
        if end is None:return None
        route=[goal.copy()]
        while end is not None:
            route.append(grid[end].copy());end=parent[end]
        route.append(start.copy());route.reverse()
        # Remove unnecessary waypoints only if the entire segment is clear.
        smooth=[route[0]]; i=0
        while i<len(route)-1:
            j=len(route)-1
            while j>i+1 and not clear(route[i],route[j]):j-=1
            smooth.append(route[j]);i=j
        return smooth
    result=search(buffer)
    if result is None and buffer>0.: result=search(0.)
    return result


class AstarNavigation:
    def __init__(self):
        self.enabled=False
        self.reset()

    def reset(self):
        self.key=None
        self.routes={}
        self.index={}
        self.last_plan={}
        self.blocked={}
        self.anchor={}
        self.retries={}

    def target(self, mode, z, goal, obstacles, c, t):
        if not self.enabled:return goal
        key=(tuple(goal),tuple((o.x,o.y,o.radius) for o in obstacles if o.kind=='red'))
        if key!=self.key:
            self.reset();self.key=key
        q=point(z,c)
        if np.linalg.norm(z[:2]-goal)<.10:return goal
        # Retry once every 2 simulated seconds if no route was found or
        # after sustained low speed. All controllers use identical logic.
        if mode not in self.routes or ((self.routes[mode] is None or self.blocked.get(mode,0.)>=3.)
                                       and t-self.last_plan.get(mode,-np.inf)>=2.):
            recovering=mode in self.routes and self.routes[mode] is not None
            route=astar_path(q,goal,obstacles,c)
            if recovering:
                red=[o for o in obstacles if o.kind=='red']
                if red:
                    # Try the other side of the red cluster after a stall.
                    # No orange obstacle is supplied to the global planner.
                    mid=np.mean([o.center for o in red],axis=0)
                    xmin,xmax,ymin,ymax=ARENA
                    side=1 if q[1]<mid[1] else -1
                    k=self.retries.get(mode,0);self.retries[mode]=k+1
                    if k%2:side=-side
                    for sy in (side,-side):
                        via=np.array([np.clip(mid[0],xmin+.2,xmax-.2),ymax-.25 if sy>0 else ymin+.25])
                        first=astar_path(q,via,obstacles,c)
                        second=astar_path(via,goal,obstacles,c)
                        if first is not None and second is not None:
                            route=first+second[1:];break
            self.routes[mode]=route
            self.index[mode]=1;self.last_plan[mode]=t;self.blocked[mode]=0.
            self.anchor[mode]=q.copy()
        path=self.routes[mode]
        if path is None:return None
        i=self.index[mode]
        while i<len(path)-1 and np.linalg.norm(q-path[i])<.06:i+=1
        self.index[mode]=i
        # Intermediate targets track q. The final target is the original
        # robot-center goal, so the existing arrival criterion is unchanged.
        if i==len(path)-1 and np.linalg.norm(q-goal)<.28:return goal
        d=path[i]-q
        # Short look-ahead limits corner cutting and wheel saturation.
        return z[:2]+d*min(1.,.50/max(np.linalg.norm(d),1e-12))

    def observe(self,mode,u,z,goal,c):
        if not self.enabled or np.linalg.norm(z[:2]-goal)<.10:
            self.blocked[mode]=0.;return
        q=point(z,c)
        anchor=self.anchor.get(mode,q)
        if np.linalg.norm(q-anchor)>.12:
            self.anchor[mode]=q.copy();self.blocked[mode]=0.
        else:
            self.blocked[mode]=self.blocked.get(mode,0.)+c.dt


# Presets are deterministic demonstration cases, not a statistical benchmark.
# Coordinates are metres, heading is radians; simulation time step is 0.05 s.
BASE_OBSTACLES = [(3.2,.60,.60,'red'),(3.55,-.90,.65,'orange')]

def scenario(name, description, obstacles, a1=2., a2=.8, weight=4., planner=False):
    return dict(name=name, description=description, start=[0.,.2,0.], goal=[7.,.2],
                obstacles=[dict(x=x,y=y,radius=r,kind=k) for x,y,r,k in obstacles],
                a1=a1,a2=a2,weight=weight,planner=planner,radius=.55,speed=2.)

SCENARIOS = [
    scenario('01 | Baseline: all succeed','Compatible constraints; all four should arrive without collision.',
             [(3.4,1.8,.50,'red'),(4.0,-1.7,.50,'orange')]),
    scenario('02 | H better than R','Both arrive; compare arrival time, orange integral and minimum gaps.',
             [(3.48,.59,.88,'red'),(4.32,-.59,.69,'orange')],1.,.8,4.),
    scenario('03 | R better than H','Both arrive; R takes the other side and avoids the orange zone.',BASE_OBSTACLES,1.,.4,4.),
    scenario('04 | H reference failure (small)','Reconstruction of screenshot 1: the orange-only reference becomes infeasible.',BASE_OBSTACLES,3.1,2.5,1.2),
    scenario('05 | H reference failure (large)','Approximate screenshot 2: overlapping circles, deeper orange penetration.',
             [(3.82,1.30,1.19,'red'),(3.66,-.50,1.19,'orange')],1.9,.9,.9),
    scenario('06 | Local deadlock','Three red circles and an orange zone; try enabling A*.',
             [(2.75,.15,.55,'red'),(4.05,.95,.55,'red'),(4.15,-.58,.55,'red'),(3.45,-1.65,.55,'orange')],2.,.8,6.6),
    scenario('07 | A* detour','Same scene as 06, but the shared red-only planner is enabled.',
             [(2.75,.15,.55,'red'),(4.05,.95,.55,'red'),(4.15,-.58,.55,'red'),(3.45,-1.65,.55,'orange')],2.,.8,6.6,True),
    scenario('08 | Near-equivalent R and H','Both relaxed controllers can follow similar trajectories.',BASE_OBSTACLES,1.,.8,4.),
    scenario('09 | R deadlock, H succeeds',
             'R and strict CBF stop at a feasible local equilibrium. H reaches the goal without entering either obstacle. A* is off.',
             [(3.76,.49,1.18,'red'),(4.56,-.22,.56,'orange')],4.,2.,1.),
]
LIMITS = {'radius':(.1,1.8),'speed':(.25,2.),'weight':(.1,30.),'a1':(.1,10.),'a2':(.1,10.)}

def validate_scene(data, c=C):
    if not isinstance(data,dict): raise ValueError('Scenario must be a JSON object.')
    out={}
    for key,(lo,hi) in LIMITS.items():
        x=float(data.get(key, {'radius':.55,'speed':1.,'weight':c.weight,'a1':c.a1,'a2':c.a2}[key]))
        if not math.isfinite(x) or not lo<=x<=hi:raise ValueError(f'{key}: expected {lo} to {hi}.')
        out[key]=x
    xmin,xmax,ymin,ymax=ARENA
    for key,n,default in [('start',3,c.start),('goal',2,c.goal)]:
        v=np.asarray(data.get(key,default),float)
        if v.shape!=(n,) or not np.isfinite(v).all() or not (xmin<=v[0]<=xmax and ymin<=v[1]<=ymax):
            raise ValueError(f'Invalid {key}.')
        out[key]=v.tolist()
    raw=data.get('obstacles',[])
    if not isinstance(raw,list) or len(raw)>100:raise ValueError('Expected at most 100 obstacles.')
    out['obstacles']=[]
    for o in raw:
        x,y,r=map(float,(o['x'],o['y'],o['radius']));kind=o['kind']
        if kind not in ('red','orange') or not all(map(math.isfinite,(x,y,r))) or not .1<=r<=1.8 or not (xmin+r<=x<=xmax-r and ymin+r<=y<=ymax-r):raise ValueError('Invalid obstacle or outside arena.')
        if kind=='red' and np.linalg.norm(point(np.array(out['start']),c)-[x,y])<r+c.margin+1e-6:raise ValueError('Red obstacle overlaps initial safety envelope.')
        out['obstacles'].append(dict(x=x,y=y,radius=r,kind=kind))
    if not isinstance(data.get('planner',False),bool):raise ValueError('planner must be true or false.')
    out['planner']=data.get('planner',False)
    out['name']=str(data.get('name','Custom scene'))[:120]
    out['description']=str(data.get('description',''))[:500]
    return out


class LiveSimulation:
    def __init__(self,c):
        self.c=replace(c,guard=0.)
        self.goal=np.array(c.goal,dtype=float)
        self.obstacles=[]
        self.nav=AstarNavigation()
        self.reset()

    def reset(self):
        self.nav.reset()
        self.t=0.
        self.goal_since=0.
        self.z={m:np.array(self.c.start,dtype=float) for m in MODES}
        self.paths={m:[self.z[m].copy()] for m in MODES}
        self.status={m:'Ready' for m in MODES}
        self.slack={m:0. for m in MODES}
        self.command={m:np.zeros(2) for m in MODES}
        self.min_red={m:np.inf for m in MODES}
        self.orange_integral={m:0. for m in MODES}
        self.failures={m:0 for m in MODES}
        self.arrival={m:None for m in MODES}
        self.first_failure={m:None for m in MODES}
        self.min_orange={m:np.inf for m in MODES}
        self.orange_time={m:0. for m in MODES}
        self.distance={m:0. for m in MODES}
        self.orange_at_arrival={m:None for m in MODES}

    def load_scene(self,data):
        data=validate_scene(data,self.c)
        self.c=replace(self.c,start=tuple(data['start']),goal=tuple(data['goal']),a1=data['a1'],a2=data['a2'],weight=data['weight'])
        self.goal=np.array(data['goal'],float)
        self.obstacles=[Obstacle(**o) for o in data['obstacles']]
        self.nav.enabled=data['planner']
        self.reset()
        return data

    def retarget(self,p):
        if np.linalg.norm(self.goal-p)>1e-9:
            self.goal=np.array(p,float)
            # A new target starts a new arrival timer, but safety metrics and paths
            # remain cumulative until Reset. Presets start all metrics from zero.
            self.goal_since=self.t
            self.arrival={m:None for m in MODES}
            self.orange_at_arrival={m:None for m in MODES}
            self.nav.reset()

    def clearances(self,z):
        r=[circle_body_clearance(z,o,self.c) for o in self.obstacles if o.kind=='red']
        s=[circle_body_clearance(z,o,self.c) for o in self.obstacles if o.kind=='orange']
        return min(r,default=np.inf),min(s,default=np.inf)

    def step(self):
        c=self.c
        for m in MODES:
            z=self.z[m]
            # Always solve, even at the goal: zero is only the desired velocity,
            # and an edit can require corrective motion.
            target=self.nav.target(m,z,self.goal,self.obstacles,c,self.t)
            no_route=target is None
            # No route: request zero nominal velocity, still run the safety filter.
            if no_route:target=z[:2]
            w,slack,status=interactive_controller(m,z,target,self.obstacles,c)
            self.slack[m]=slack
            if w is None:
                self.failures[m]+=1
                if self.first_failure[m] is None:self.first_failure[m]=self.t
                self.status[m]=status+' / frozen'
                # Freeze this simulated branch, NOT a claimed safe fallback.
                self.command[m]=np.zeros(2)
                r,s=self.clearances(z)
                self.min_red[m]=min(self.min_red[m],r)
                self.orange_integral[m]+=c.dt*max(0.,-s)
                self.min_orange[m]=min(self.min_orange[m],s)
                self.orange_time[m]+=c.dt*float(s<0.)
                continue
            u=np.linalg.solve(J(z,c),w)
            self.command[m]=u
            self.nav.observe(m,u,z,self.goal,c)
            times=np.linspace(0,c.dt,max(2,int(np.ceil(c.dt/.01))+1))
            clear=np.array([self.clearances(advance(z,u,t)) for t in times])
            self.min_red[m]=min(self.min_red[m],clear[:,0].min())
            self.orange_integral[m]+=trapezoid(np.maximum(0.,-clear[:,1]),times)
            self.min_orange[m]=min(self.min_orange[m],clear[:,1].min())
            self.orange_time[m]+=trapezoid((clear[:,1]<0.).astype(float),times)
            self.distance[m]+=abs(u[0])*c.dt
            self.z[m]=advance(z,u,c.dt)
            if self.arrival[m] is None and np.linalg.norm(self.z[m][:2]-self.goal)<.10:
                self.arrival[m]=self.t+c.dt-self.goal_since
                self.orange_at_arrival[m]=self.orange_integral[m]
            self.paths[m].append(self.z[m].copy())
            if len(self.paths[m])>1400:self.paths[m].pop(0)
            if clear[:,0].min()<-1e-7: self.status[m]='RED COLLISION'
            elif np.linalg.norm(self.z[m][:2]-self.goal)<.10: self.status[m]='Goal reached'
            elif no_route: self.status[m]='A*: no route / safety hold'
            elif np.linalg.norm(u)<.015: self.status[m]='Stopped / local deadlock'
            else: self.status[m]='Running'
        self.t+=c.dt

    def add(self,x,y,radius,kind):
        ob=Obstacle(float(x),float(y),float(radius),kind)
        # Red edits must not instantly invalidate the conservative safe set of
        # any branch. Orange edits may overlap robots to induce a conflict.
        if kind=='red' and any(np.linalg.norm(point(z,self.c)-ob.center)<ob.radius+self.c.margin+1e-6 for z in self.z.values()):
            return False
        self.obstacles.append(ob)
        return True

    def remove(self,x,y):
        if not self.obstacles:return False
        ds=[np.linalg.norm(o.center-[x,y])-o.radius for o in self.obstacles]
        i=int(np.argmin(ds))
        if ds[i]>.18:return False
        self.obstacles.pop(i);return True

def launch_interactive(c=C, test=False):
    import tkinter as tk
    from tkinter import ttk, filedialog, messagebox
    from math import cos,sin
    sim=LiveSimulation(c)
    root=tk.Tk();root.title('FORC | Interactive differential-drive safety filters')
    root.geometry('1300x850');root.minsize(1020,680)
    controls=ttk.Frame(root,padding=8);controls.pack(fill='x')
    running=tk.BooleanVar(value=False); tool=tk.StringVar(value='red')
    radius=tk.DoubleVar(value=.55); speed=tk.DoubleVar(value=1.); weight=tk.DoubleVar(value=c.weight)
    msg=tk.StringVar(value='Paused. Select a tool and click inside any panel. All four share the same world.')
    clock=tk.StringVar(); canvas=tk.Canvas(root,bg='#e9edf1',highlightthickness=0);canvas.pack(fill='both',expand=True)
    foot=ttk.Frame(root,padding=(10,5));foot.pack(fill='x')
    ttk.Label(foot,textvariable=msg,wraplength=1050).pack(side='left',fill='x',expand=True)
    ttk.Label(foot,textvariable=clock).pack(side='right')
    play=ttk.Button(controls,text='Start / Resume',width=15)
    def toggle():
        running.set(not running.get());play.configure(text='Pause' if running.get() else 'Start / Resume')
    play.configure(command=toggle);play.grid(row=0,column=0,padx=3)
    def reset():
        running.set(False);play.configure(text='Start / Resume');sim.reset();msg.set('Robots reset; obstacles and goal kept.');draw()
    ttk.Button(controls,text='Reset robots',command=reset).grid(row=0,column=1,padx=3)
    def clear():
        sim.obstacles.clear();msg.set('All obstacles removed.');draw()
    ttk.Button(controls,text='Clear obstacles',command=clear).grid(row=0,column=2,padx=3)
    ttk.Label(controls,text='Tool:').grid(row=0,column=4,padx=(12,2))
    for i,(label,val) in enumerate([('Red / hard','red'),('Orange / soft','orange'),('Move goal','goal'),('Delete','delete')]):
        ttk.Radiobutton(controls,text=label,variable=tool,value=val).grid(row=0,column=5+i,padx=2)
    planner=tk.BooleanVar(value=False)
    def toggle_planner():
        sim.nav.enabled=planner.get();sim.nav.reset()
        msg.set('A* ON: red obstacles only.' if planner.get() else 'A* OFF: direct goal control.')
        draw()
    ttk.Checkbutton(controls,text='A* path planning',variable=planner,command=toggle_planner).grid(row=2,column=0,columnspan=3,sticky='w',pady=(6,0))
    a_red=tk.DoubleVar(value=c.a1);a_orange=tk.DoubleVar(value=c.a2)
    numeric={}
    def parameter(key,label,var,row,col,length=110,digits=2,foreground=None):
        lo,hi=LIMITS[key]
        opts={'foreground':foreground} if foreground else {}
        ttk.Label(controls,text=label,**opts).grid(row=row,column=col,sticky='e',pady=(6,0))
        text=tk.StringVar(value=f'{var.get():.{digits}f}')
        entry=ttk.Entry(controls,textvariable=text,width=7)
        entry.grid(row=row,column=col+2,sticky='w',pady=(6,0),padx=(3,8))
        def apply(value):
            var.set(value);text.set(f'{value:.12g}')
            if key in ('a1','a2','weight'):sim.c=replace(sim.c,**{key:value})
        def slide(v):apply(round(float(v),digits))
        def commit(event=None):
            try:
                v=float(text.get().strip().replace(',','.'))
                if not math.isfinite(v) or not lo<=v<=hi:raise ValueError()
            except ValueError:
                text.set(f'{var.get():.12g}');msg.set(f'{label}: enter a number from {lo} to {hi}.');return
            apply(v)
        entry.bind('<Return>',commit);entry.bind('<FocusOut>',commit)
        scale=ttk.Scale(controls,from_=lo,to=hi,variable=var,command=slide,length=length)
        scale.grid(row=row,column=col+1,pady=(6,0))
        numeric[key]=(apply,entry,text,scale)
    parameter('radius','Radius (m)',radius,1,0,135)
    parameter('weight','Weight λ',weight,1,3)
    parameter('speed','Speed ×',speed,1,6)
    parameter('a1','a1 Red / hard',a_red,2,3,foreground='#b52d2d')
    parameter('a2','a2 Orange / soft',a_orange,2,6,foreground='#ad6910')
    scene_bar=ttk.Frame(controls);scene_bar.grid(row=3,column=0,columnspan=9,sticky='ew',pady=(8,0))
    ttk.Label(scene_bar,text='Scenario:').pack(side='left')
    selected=tk.StringVar(value=SCENARIOS[0]['name'])
    combo=ttk.Combobox(scene_bar,textvariable=selected,values=[d['name'] for d in SCENARIOS],state='readonly',width=38)
    combo.pack(side='left',padx=5)
    scene_name='Custom scene'
    def load(data):
        nonlocal scene_name
        data=sim.load_scene(data)
        running.set(False);play.configure(text='Start / Resume')
        scene_name=data['name'];planner.set(data['planner'])
        selected.set(data['name'] if data['name'] in [s['name'] for s in SCENARIOS] else '')
        for k in LIMITS:numeric[k][0](data[k])
        msg.set(f"{data['name']}: {data['description']} Press Start.");draw()
    def load_preset():
        data=next((d for d in SCENARIOS if d['name']==selected.get()),None)
        if data is not None:load(data)
        else:msg.set('Select a built-in scenario first.')
    ttk.Button(scene_bar,text='Load preset',command=load_preset).pack(side='left',padx=3)
    def save_json():
        fn=filedialog.asksaveasfilename(defaultextension='.json',filetypes=[('Scenario JSON','*.json')])
        if not fn:return
        data=dict(name=scene_name+' (saved)',description='Saved custom environment and settings; robots restart from start.',
                  start=list(sim.c.start),goal=sim.goal.tolist(),obstacles=[vars(o) for o in sim.obstacles],planner=planner.get(),
                  **{k:float(v.get()) for k,v in [('radius',radius),('speed',speed),('weight',weight),('a1',a_red),('a2',a_orange)]})
        try:Path(fn).write_text(json.dumps(validate_scene(data,sim.c),indent=2),encoding='utf-8');msg.set('Scenario saved: '+Path(fn).name)
        except (OSError,ValueError,TypeError) as e:messagebox.showerror('Save failed',str(e))
    def open_json():
        fn=filedialog.askopenfilename(filetypes=[('Scenario JSON','*.json'),('All files','*.*')])
        if not fn:return
        try:load(json.loads(Path(fn).read_text(encoding='utf-8')))
        except (OSError,ValueError,TypeError,KeyError) as e:messagebox.showerror('Invalid scenario',str(e))
    ttk.Button(scene_bar,text='Open JSON',command=open_json).pack(side='left',padx=3)
    ttk.Button(scene_bar,text='Save JSON',command=save_json).pack(side='left',padx=3)
    def results():
        win=tk.Toplevel(root);win.title('Comparison at current simulation time')
        cols=('mode','arrival','red','orange','depth','inside','distance','fail','first')
        tab=ttk.Treeview(win,columns=cols,show='headings',height=4)
        labels=('Controller','Arrival s','Min red m','Orange ∫ m·s','Max depth m','Inside s','Path m','Failed steps','First fail s')
        for col,label in zip(cols,labels):tab.heading(col,text=label);tab.column(col,width=107,anchor='center')
        fmt=lambda v:'—' if v is None or not np.isfinite(v) else f'{v:.2f}'
        for m in MODES:
            tab.insert('', 'end',values=(m,fmt(sim.arrival[m]),fmt(sim.min_red[m]),fmt(sim.orange_integral[m]),fmt(max(0.,-sim.min_orange[m])),fmt(sim.orange_time[m]),fmt(sim.distance[m]),sim.failures[m],fmt(sim.first_failure[m])))
        tab.pack(padx=10,pady=10)
        ttk.Label(win,text=f'Snapshot at t={sim.t:.2f} s. Arrival = first entry within 0.10 m of current goal. Other metrics cumulative since reset.').pack(padx=10,pady=(0,10))
    ttk.Button(scene_bar,text='Results',command=results).pack(side='left',padx=3)
    ttk.Button(controls,text='Example scene',command=lambda:load(SCENARIOS[-1])).grid(row=0,column=3,padx=3)
    panels=[]; xmin,xmax,ymin,ymax=ARENA
    obstacle_fill={'red':'#f1a4a0','orange':'#ffd596'}; obstacle_edge={'red':'#c23b3b','orange':'#cc841b'}
    def draw():
        canvas.delete('all');panels.clear();W=max(canvas.winfo_width(),10);H=max(canvas.winfo_height(),10)
        if W<100 or H<100:return
        for i,m in enumerate(MODES):
            col,row=i%2,i//2; px=col*W/2+8;py=row*H/2+6;pw=W/2-16;ph=H/2-12
            canvas.create_rectangle(px,py,px+pw,py+ph,fill='white',outline='#c6cfd8')
            canvas.create_text(px+12,py+13,text=m,anchor='w',font=('Arial',12,'bold'),fill='#263746')
            status=sim.status[m]; bad='infeasible' in status or 'COLLISION' in status or 'failed' in status
            canvas.create_text(px+pw-12,py+13,text=status,anchor='e',font=('Arial',9,'bold'),fill='#b52d2d' if bad else '#377064')
            scale=min((pw-48)/(xmax-xmin),(ph-94)/(ymax-ymin)); ox=px+(pw-(xmax-xmin)*scale)/2;oy=py+30
            def xy(x,y):return ox+(x-xmin)*scale,oy+(ymax-y)*scale
            X0,Y0=xy(xmin,ymax);X1,Y1=xy(xmax,ymin);panels.append((X0,Y0,X1,Y1,scale))
            canvas.create_rectangle(X0,Y0,X1,Y1,fill='#f8fafc',outline='#d5dde5')
            for x in range(int(xmin),int(xmax)+1):
                a,b=xy(x,ymin);d,e=xy(x,ymax);canvas.create_line(a,b,d,e,fill='#e4e9ef')
            for y in range(int(ymin),int(ymax)+1):
                a,b=xy(xmin,y);d,e=xy(xmax,y);canvas.create_line(a,b,d,e,fill='#e4e9ef')
            for ob in sim.obstacles:
                x,y=xy(ob.x,ob.y); rr=ob.radius*scale
                canvas.create_oval(x-rr,y-rr,x+rr,y+rr,fill=obstacle_fill[ob.kind],outline=obstacle_edge[ob.kind],width=2)
            gx,gy=xy(*sim.goal);canvas.create_oval(gx-8,gy-8,gx+8,gy+8,outline='#15803d',width=2);canvas.create_line(gx-11,gy,gx+11,gy,fill='#15803d');canvas.create_line(gx,gy-11,gx,gy+11,fill='#15803d')
            route=sim.nav.routes.get(m) if sim.nav.enabled else None
            if route is not None and len(route)>1:
                planned=[v for p in route for v in xy(*p)]
                canvas.create_line(*planned,fill='#536b80',width=1.5,dash=(5,4))
            path=sim.paths[m]
            if len(path)>1:
                coords=[v for p in path for v in xy(*p[:2])];canvas.create_line(*coords,fill=COLORS[m],width=1.6)
            z=sim.z[m];co,si=cos(z[2]),sin(z[2])
            def local(a,b):return xy(z[0]+co*a-si*b,z[1]+si*a+co*b)
            def poly(points,fill,outline):canvas.create_polygon(*[v for p in points for v in local(*p)],fill=fill,outline=outline,width=1)
            L,B=sim.c.body_length/2,sim.c.body_width/2
            poly([(-L,-B),(L,-B),(L,B),(-L,B)],COLORS[m],'#263746')
            for side in (-1,1):
                yc=side*sim.c.track/2;ww=max(.015,B-sim.c.track/2);wl=sim.c.wheel_radius
                poly([(-wl,yc-ww),(wl,yc-ww),(wl,yc+ww),(-wl,yc+ww)],'#263746','#263746')
            a,b=local(0,0);d,e=local(L+.09,0);canvas.create_line(a,b,d,e,fill='#1d2834',width=2,arrow='last')
            qx,qy=xy(*point(z,sim.c));canvas.create_oval(qx-2,qy-2,qx+2,qy+2,fill='#111827',outline='')
            r,o=sim.clearances(z); minr=sim.min_red[m];delta=sim.slack[m];v,om=sim.command[m]
            fmt=lambda x:'—' if x is None or not np.isfinite(x) else f'{x:.2f}'
            canvas.create_text(px+12,py+ph-46,anchor='w',font=('Arial',9),fill='#344454',text=f'Red gap: {fmt(r)} m   |   min: {fmt(minr)} m   |   Orange gap: {fmt(o)} m   |   slack: {fmt(delta)}')
            canvas.create_text(px+12,py+ph-30,anchor='w',font=('Arial',9),fill='#344454',text=f'v: {v:.2f} m/s   |   ω: {om:.2f} rad/s   |   Orange ∫: {sim.orange_integral[m]:.2f} m·s   |   Failed steps: {sim.failures[m]}')
            canvas.create_text(px+12,py+ph-14,anchor='w',font=('Arial',9),fill='#344454',text=f'Arrival: {fmt(sim.arrival[m])} s   |   Orange max depth: {max(0.,-sim.min_orange[m]):.2f} m   |   Inside: {sim.orange_time[m]:.2f} s   |   First failure: {fmt(sim.first_failure[m])} s')
        clock.set(f't = {sim.t:.1f} s  |  {len(sim.obstacles)} obstacles')
    def world(e):
        for a,b,d,f,k in panels:
            if a<=e.x<=d and b<=e.y<=f:return (xmin+(e.x-a)/k,ymax-(e.y-b)/k)
        return None
    def click(e,delete=False):
        p=world(e)
        if p is None:return
        mode='delete' if delete else tool.get()
        if mode=='goal':
            sim.retarget(p);msg.set(f'New goal: ({p[0]:.2f}, {p[1]:.2f}) m. All controllers retargeted.')
        elif mode=='delete':
            msg.set('Obstacle removed.' if sim.remove(*p) else 'Click an obstacle to remove it.')
        else:
            r=radius.get()
            if not (xmin+r<=p[0]<=xmax-r and ymin+r<=p[1]<=ymax-r):
                msg.set('Obstacle must fit inside the displayed arena.');return
            ok=sim.add(*p,r,mode)
            msg.set(f'{mode.title()} obstacle added.' if ok else 'Red placement rejected: it overlaps a robot’s conservative safety envelope. Move it farther away or use orange.')
        draw()
    canvas.bind('<Button-1>',click);canvas.bind('<Button-3>',lambda e:click(e,True))
    canvas.bind('<B1-Motion>',lambda e:click(e) if tool.get()=='goal' else None)
    canvas.bind('<Configure>',lambda e:draw());root.bind('<space>',lambda e:toggle() if not isinstance(e.widget,(ttk.Entry,ttk.Combobox)) else None)
    def tick():
        if running.get():
            sim.step();draw()
        root.after(max(8,int(1000*sim.c.dt/speed.get())),tick)
    load(SCENARIOS[0])
    root.after(100,tick)
    if test:
        root.update();load(SCENARIOS[3]);root.update();assert len(panels)==4 and len(sim.obstacles)==2
        for key,value in [('a1',3.24),('a2',1.73),('weight',2.45),('radius',.32),('speed',1.25)]:
            apply,entry,text,scale=numeric[key];entry.focus_force();root.update();text.set(str(value));entry.event_generate('<Return>');root.update()
            assert abs(float(text.get())-value)<1e-9,(key,text.get())
            if key in ('a1','a2','weight'):assert abs(getattr(sim.c,key)-value)<1e-9
        numeric['a1'][3].set(4.2);root.update();assert abs(sim.c.a1-4.2)<1e-9
        numeric['a2'][1].focus_force();root.update();numeric['a2'][2].set('bad');numeric['a2'][1].event_generate('<Return>');root.update();assert sim.c.a2==1.73
        load(SCENARIOS[6]);assert sim.nav.enabled and planner.get();assert sim.t==0.
        for _ in range(3):sim.step()
        load(SCENARIOS[0]);assert not sim.nav.enabled and not planner.get() and sim.t==0.
        a,b,d,f,k=panels[0]
        tool.set('goal');canvas.event_generate('<Button-1>',x=int(a+(6.-xmin)*k),y=int(b+(ymax+1.)*k));root.update();assert np.linalg.norm(sim.goal-[6.,-1.])<.08
        root.destroy();return sim
    root.mainloop()

def benchmark(seconds=25.):
    """Fixed-horizon headless run of the same LiveSimulation.step as the GUI."""
    results=[]
    for preset in SCENARIOS:
        sim=LiveSimulation(C);sim.load_scene(preset)
        for _ in range(round(seconds/sim.c.dt)):sim.step()
        row={'scenario':preset['name'],'horizon_s':seconds,'controllers':{}}
        for m in MODES:
            finite=lambda v:float(v) if v is not None and np.isfinite(v) else None
            row['controllers'][m]=dict(arrival_s=finite(sim.arrival[m]),min_red_m=finite(sim.min_red[m]),
                orange_integral_m_s=finite(sim.orange_integral[m]),orange_at_arrival_m_s=finite(sim.orange_at_arrival[m]),
                max_orange_depth_m=max(0.,-sim.min_orange[m]),orange_inside_s=sim.orange_time[m],distance_m=sim.distance[m],
                failed_steps=sim.failures[m],first_failure_s=finite(sim.first_failure[m]),status=sim.status[m])
        results.append(row)
    return results

if __name__ == "__main__":
    parser=argparse.ArgumentParser(description='Interactive differential-drive CBF study')
    parser.add_argument('--benchmark',action='store_true',help='Run all built-in scenarios without GUI')
    parser.add_argument('--seconds',type=float,default=25.,help='Benchmark horizon (simulation seconds)')
    parser.add_argument('--gui-test',action='store_true',help='Exercise Tk controls and exit')
    args=parser.parse_args()
    if args.benchmark:
        if not math.isfinite(args.seconds) or args.seconds<=0:parser.error('--seconds must be positive')
        print(json.dumps(benchmark(args.seconds),indent=2,allow_nan=False))
    else:launch_interactive(test=args.gui_test)
