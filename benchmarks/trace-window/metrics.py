"""All confusion counts are occupied source pixels, not number of recovered paths."""
import numpy as np
from scipy.ndimage import distance_transform_edt
from fixtures import PAD


def dist(m):
    return distance_transform_edt(~m) if m.any() else np.full(m.shape,np.inf)


def centres(doc,box):
    x0,y0,x1,y1=box
    h,w=y1-y0+2*PAD,x1-x0+2*PAD
    out=np.zeros((h,w),bool)
    for path in doc.paths:
        if path.hidden: continue
        pts=np.asarray(path.points,np.float64)-[x0-PAD,y0-PAD]
        lo=pts.min(axis=0); hi=pts.max(axis=0)
        if hi[0]<0 or hi[1]<0 or lo[0]>=w or lo[1]>=h: continue
        segments=np.diff(pts,axis=0)
        if len(segments):
            n=np.maximum(1,np.ceil(np.hypot(*segments.T)/.35).astype(int)); which=np.repeat(np.arange(len(n)),n)
            starts=np.r_[0,np.cumsum(n)[:-1]]
            t=(np.arange(len(which))-starts[which])/n[which]
            pts=np.vstack((pts[which]+segments[which]*t[:,None],pts[-1]))
        xx,yy=np.floor(pts).astype(int).T
        inside=(xx>=0)&(xx<w)&(yy>=0)&(yy<h); out[yy[inside],xx[inside]]=True
    return out


def score(scene, pred, alpha, gt_dist=None):
    # Collar pixels can match targets just across the scored border without themselves being counted as TPs.
    roi=np.s_[PAD:-PAD,PAD:-PAD]; gt=scene.centres[roi]; fp=scene.footprint[roi]; painted=alpha[roi]
    dtruth=dist(scene.centres) if gt_dist is None else gt_dist
    dpred=dist(pred); p=pred[roi]; pd=dpred[roi]; gd=dtruth[roi]
    n=int(p.sum()); g=int(gt.sum()); m={'pred_px':n,'target_px':g,'roi_area':p.size}
    for tol,s in [(0,'0'),(1.5,'15'),(3,'3')]:
        a=int((p & (gd<=tol)).sum()); b=int((gt & (pd<=tol)).sum())
        m.update({f'tp_pred{s}':a,f'tp_gt{s}':b,f'fp{s}':n-a,f'fn{s}':g-b,
                  f'p{s}':a/n if n else None,f'r{s}':b/g if g else None})
    union=int((painted|fp).sum()); m['iou']=int((painted&fp).sum())/union if union else None
    m['paint_extra']=int((painted&~fp).sum()); m['paint_missing']=int((fp&~painted).sum())
    border=np.ones(gt.shape,bool); border[4:-4,4:-4]=False
    for key,band in [('edge',border),('interior',~border)]:
        m[key+'_area']=int(band.sum()); m[key+'_fp']=int((band&p&(gd>1.5)).sum()); m[key+'_fn']=int((band&gt&(pd>1.5)).sum())
    m['neg_area']=int((gd>3).sum()); m['neg_fp']=int((p&(gd>3)).sum())
    outside=alpha.copy(); outside[roi]=False
    m['spill']=int(outside.sum()); m['spill_unmatched']=int((outside&~scene.footprint).sum())
    m['dots_hit']=sum(bool(pd[y,x]<=1.5) for y,x in scene.dot_centres); m['dots_n']=len(scene.dot_centres)
    m['gaps_inked']=sum(bool(painted[y,x]) for y,x in scene.gaps); m['gaps_n']=len(scene.gaps)
    return m
