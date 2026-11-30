"""Deterministic original scenes, independent of all PixelCanvas engine code."""
from dataclasses import dataclass
import numpy as np

FAMILIES = ('glyphs', 'dots', 'wires', 'broad', 'blank', 'noise')
SIZES = (1536, 2048)
SEEDS = tuple(range(101, 109))
PAD = 8

@dataclass
class Scene:
    rgb: np.ndarray
    box: tuple
    centres: np.ndarray  # ROI plus a PAD collar on all sides
    footprint: np.ndarray
    dot_centres: list
    gaps: list


def make(side, seed, family):
    rng = np.random.default_rng(seed)
    w, h = (384, 320) if seed % 2 else (768, 640)
    x0 = (side-w)//2 + int(rng.integers(-81, 82))
    y0 = (side-h)//2 + int(rng.integers(-77, 78))
    margin = 32  # rendering extends past the crop; no artificial image seam at ROI edges
    shape = (h+2*margin, w+2*margin)
    paper = 234.
    tile = np.full(shape, paper)
    if family == 'noise': tile += rng.normal(0, 5, size=shape)
    ink = np.zeros(shape, np.float32); truth = np.zeros(shape, bool); dots, gaps = [], []

    def segment(a, b, width, value, target=True, dot=False):
        # Analytic distance to finite source segments. Here pixel-index n means physical n+0.5.
        ax, ay = a; bx, by = b
        xlo = max(0, int(np.floor(min(ax,bx)-width/2-2))+margin)
        xhi = min(shape[1], int(np.ceil(max(ax,bx)+width/2+2))+margin+1)
        ylo = max(0, int(np.floor(min(ay,by)-width/2-2))+margin)
        yhi = min(shape[0], int(np.ceil(max(ay,by)+width/2+2))+margin+1)
        if xhi <= xlo or yhi <= ylo: return
        yy, xx = np.ogrid[ylo-margin:yhi-margin,xlo-margin:xhi-margin]
        dx, dy = bx-ax, by-ay
        t = np.clip(((xx-ax)*dx+(yy-ay)*dy)/max(dx*dx+dy*dy,1e-12),0,1)
        d = np.hypot(xx-ax-t*dx, yy-ay-t*dy)
        aa = np.clip(.5+width/2-d,0,1); sl = np.s_[ylo:yhi,xlo:xhi]
        tile[sl] = np.minimum(tile[sl],paper + (value-paper)*aa)
        if target:
            np.maximum(ink[sl],aa,out=ink[sl])
            if not dot: truth[sl] |= (d <= .6)
            else:
                py, px = int(np.floor(ay+.5)), int(np.floor(ax+.5)); truth[py+margin,px+margin] = True
                dots.append((py,px))

    if family == 'glyphs':
        for iy in range(4):
            for ix in range(6):
                x=(.10+ix*.15)*w+rng.uniform(-3,3); y=(.12+iy*.23)*h+rng.uniform(-3,3)
                width=(.85,1.3,2.1)[(ix+iy)%3]; val=(48,92,142)[(2*ix+iy+seed)%3]
                dx,dy=rng.uniform(7,13),rng.uniform(12,20)
                marks=[((x,y),(x,y+dy)),((x,y),(x+dx,y)),((x,y+dy),(x+dx,y+dy)),
                       ((x+dx,y),(x+dx,y+dy/2-2.6)),((x+dx,y+dy/2+2.6),(x+dx,y+dy))]
                gaps.append((int(np.floor(y+dy/2+.5)), int(np.floor(x+dx+.5))))
                if ix%2: marks.append(((x+dx+4,y+2),(x+dx+4,y+dy-2)))
                for a,b in marks: segment(a,b,width,val)
    elif family == 'dots':
        for iy in range(5):
            for ix in range(9):
                p=((.09+.10*ix)*w+rng.uniform(-1.5,1.5),(.13+.18*iy)*h+rng.uniform(-1.5,1.5))
                segment(p,p,(1.15,2.0,3.25)[(ix+iy)%3],(42,88,122)[(ix+seed)%3],dot=True)
    elif family == 'wires':
        for i,(a,b) in enumerate([(.12,.84),(.82,.10),(.47,.62),(.56,.50),(.26,.40),(.69,.30)]):
            xs=np.linspace(-30,w+30,35); u=(xs+30)/(w+60)
            ys=h*(a+(b-a)*u)+rng.uniform(4,14)*np.sin(u*2*np.pi+rng.uniform(0,2*np.pi))
            for j in range(len(xs)-1): segment((xs[j],ys[j]),(xs[j+1],ys[j+1]),(.8,1.2,1.8)[i%3],(40,103,156)[i%3])
    elif family == 'broad':
        for i in range(4):
            y=(.17+.21*i)*h+rng.uniform(-4,4); x=.12*w
            for a,b in [((x,y),(.40*w,y-9)),((.40*w,y-9),(.62*w,y+14)),((.62*w,y+14),(.85*w,y+3))]: segment(a,b,6.+i*1.4,40.+i*12)
    elif family == 'noise':
        for i in range(round(w*h/1500)):
            x,y=rng.uniform(-14,w+14),rng.uniform(-14,h+14)
            segment((x,y),(x+rng.uniform(-9,9),y+rng.uniform(-9,9)),rng.uniform(.7,1.9),rng.uniform(160,215),target=False)
    elif family != 'blank': raise ValueError(family)
    canvas=np.full((side,side,3),int(paper),np.uint8)
    canvas[y0-margin:y0+h+margin,x0-margin:x0+w+margin]=np.rint(np.clip(tile,0,255)).astype(np.uint8)[...,None]
    # Regular context outside even the score collar; global output includes real ink elsewhere.
    for k in range(4):
        canvas[side//12+k*16:side//12+k*16+5, side//12:side//3] = (63+k*10,76,92)
        canvas[side*3//4:side*7//8, side*7//8+k*8:side*7//8+k*8+3] = (125,100,88)
    sl=np.s_[margin-PAD:margin+h+PAD,margin-PAD:margin+w+PAD]
    return Scene(canvas,(x0,y0,x0+w,y0+h),truth[sl].copy(),(ink[sl]>=.5).copy(),dots,gaps)
