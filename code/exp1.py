"""Experiment 1: QR, GCQR and SLCQR with the full calibration set.

Compares quantile regression (QR), global CQR (GCQR) and spatially local CQR
(SLCQR) when all calibration data are used (Section 3.4.1 of the paper).
SLCQR is evaluated at b = 0.5, 1 and 2 times h_geo with the fixed cutoff
r_max = effective_range.

Run from reproduce_paper.ipynb (``%run -i code/exp1.py``) after the cells that
define: scores, cal_coords, test_coords, lower_quantile_te, upper_quantile_te,
y_test_np, h_geo, effective_range, alpha, data_model, test_df, p95_raster and
grid_transform.

Outputs (results/exp1/)
    table1.csv              Table 1: availability, coverage, mean width and
                            interval score of every method
    pointwise_results.npz   interval, coverage, width and score at every test
                            location (Figure 7)
    blocks/blocks_<size>m.npz  means over square blocks of 250, 500 and
                            1000 m (Figures 8, A.16 and A.17)
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import binary_erosion

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)) if "__file__" in globals() else "./code")
from slcqr import distance_local_cqr, global_conformal_correction, pointwise_interval_score

SETTINGS = dict(
    output_directory=os.environ.get("EXP1_OUTPUT_DIRECTORY", "../results/exp1"),
    distance_bandwidth_multipliers=(0.5, 1.0, 2.0),
    block_sizes_m=(250.0, 500.0, 1000.0),
    block_origin_xy=None,            # None = lower-left raster corner, the same for all sizes
    # Small blocks on the edge of the study area are merged into a neighbour.
    merge_edge_blocks=True,
    edge_min_land_fraction=0.25,
    edge_merge_max_distance_blocks=3.0,
    # A block is mapped only with enough test locations and available intervals.
    block_min_test_count=50,
    block_min_available_count=50,
    min_local_availability=0.50,
    target_column="FCH_p95",
    landcover_column="DW_dominant_class",
)

def validate(ns, cfg):
    required=('scores','cal_coords','test_coords','lower_quantile_te','upper_quantile_te',
              'y_test_np','h_geo','effective_range','alpha','data_model','test_df',
              'p95_raster','grid_transform')
    missing=[k for k in required if k not in ns]
    if missing:
        raise NameError(f'Run notebook preparation first. Missing: {missing}')
    d={k:np.asarray(ns[k],float).reshape(-1) for k in
       ('scores','lower_quantile_te','upper_quantile_te','y_test_np')}
    for k in ('cal_coords','test_coords'):
        d[k]=np.asarray(ns[k],float)
    n=len(d['y_test_np'])
    if not n or not len(d['scores']):
        raise ValueError('Calibration and test samples must be nonempty.')
    if d['cal_coords'].shape!=(len(d['scores']),2) or d['test_coords'].shape!=(n,2):
        raise ValueError('Coordinate arrays must have shape (number of observations, 2).')
    if any(not np.isfinite(v).all() for v in d.values()):
        raise ValueError('Input scores, bounds, truth and coordinates must be finite.')
    if len(d['lower_quantile_te'])!=n or len(d['upper_quantile_te'])!=n:
        raise ValueError('Test arrays must have equal lengths and identical order.')
    if np.any(d['lower_quantile_te']>d['upper_quantile_te']):
        raise ValueError('Input QR quantiles cross.')
    for k in ('h_geo','effective_range'):
        d[k]=float(ns[k])
        if not np.isfinite(d[k]) or d[k]<=0: raise ValueError(f'{k} must be positive and finite.')
    d['alpha']=float(ns['alpha'])
    if not 0<d['alpha']<1: raise ValueError('alpha must lie between zero and one.')
    for key in ('distance_bandwidth_multipliers','block_sizes_m'):
        vals=np.asarray(cfg[key],float)
        if vals.ndim!=1 or not len(vals) or np.any(~np.isfinite(vals)) or np.any(vals<=0):
            raise ValueError(f'{key} must be a nonempty list of positive finite values.')
    for key in ('block_min_test_count','block_min_available_count','edge_merge_max_distance_blocks'):
        if not np.isfinite(cfg[key]) or cfg[key]<=0: raise ValueError(f'Invalid {key}.')
    for key in ('min_local_availability','edge_min_land_fraction'):
        if not 0<=cfg[key]<=1: raise ValueError(f'{key} must be in [0,1].')
    shape=np.asarray(ns['p95_raster']).shape
    if len(shape)!=2: raise ValueError('p95_raster must be a 2D array.')
    frame=ns['test_df'];land=ns['data_model'];target=cfg['target_column'];lc=cfg['landcover_column']
    for name,df in [('test_df',frame),('data_model',land)]:
        if not isinstance(df,pd.DataFrame) or not {'row','column',target,lc}.issubset(df.columns):
            raise ValueError(f'{name} requires row, column, {target}, {lc}.')
        rc=df[['row','column']].to_numpy(float)
        if not np.isfinite(rc).all() or not np.equal(rc,np.floor(rc)).all():
            raise ValueError(f'{name} raster indices must be finite integers.')
        if df[['row','column']].duplicated().any(): raise ValueError(f'{name} has duplicate cells.')
        if np.any(rc<0) or np.any(rc[:,0]>=shape[0]) or np.any(rc[:,1]>=shape[1]):
            raise ValueError(f'{name} has raster indices outside the grid.')
    if len(frame)!=n or not np.allclose(frame[target],d['y_test_np'],rtol=1e-6,atol=1e-6):
        raise ValueError('test_df must be in the SAME order as test arrays, with matching truth.')
    rows=frame['row'].to_numpy(int);cols=frame['column'].to_numpy(int)
    valid_land=land[land[lc].notna() & land[lc].ne(0)]
    mask=np.zeros(shape,bool)
    mask[valid_land['row'].to_numpy(int),valid_land['column'].to_numpy(int)]=True
    if not mask.any() or not mask[rows,cols].all(): raise ValueError('Test cells must lie on valid land.')
    tr=ns['grid_transform'];pixel=float(tr.a)
    if not (pixel>0 and np.isclose(tr.e,-pixel) and np.isclose(tr.b,0) and np.isclose(tr.d,0)):
        raise ValueError('Maps require north-up square cells in projected metres.')
    xy=np.c_[tr.c+(cols+.5)*pixel,tr.f+(rows+.5)*tr.e]
    if not np.allclose(xy,d['test_coords'],rtol=0,atol=1e-4):
        raise ValueError('test_coords must match test_df raster-cell centers (projected metres).')
    extent=(float(tr.c),float(tr.c+shape[1]*pixel),float(tr.f+shape[0]*tr.e),float(tr.f))
    d.update(shape=shape,rows=rows,cols=cols,land=mask,pixel=pixel,extent=extent,
             transform=np.array([tr.a,tr.b,tr.c,tr.d,tr.e,tr.f],float))
    return d


def metric_arrays(lo, hi, y, alpha):
    available=np.isfinite(lo)&np.isfinite(hi)&(lo<=hi)
    result={'available':available}
    for key in ('coverage','width','interval_score'): result[key]=np.full(len(y),np.nan)
    if available.any():
        result['coverage'][available]=((lo[available]<=y[available])&(y[available]<=hi[available])).astype(float)
        result['width'][available]=hi[available]-lo[available]
        result['interval_score'][available]=pointwise_interval_score(y[available],lo[available],hi[available],alpha)
    return result


def construct_intervals(d, coords, lo, hi, bandwidths):
    n=len(coords);q=global_conformal_correction(d['scores'],d['alpha'])
    results={'QR':dict(lo=lo.copy(),hi=hi.copy(),qhat=np.zeros(n),ess=np.full(n,np.nan)),
             'GCQR':dict(lo=lo-q,hi=hi+q,qhat=np.full(n,q),ess=np.full(n,len(d['scores'])))}
    for h in bandwidths:
        name=f'SLCQR (b = {h:.0f} m)'
        results[name]=distance_local_cqr(d['scores'],d['cal_coords'],coords,lo,hi,
            d['alpha'],float(h),d['effective_range'],test_weight=1.)
    return results


def block_geometry(d,size,origin):
    """Every land-cell center belongs to one fixed square; no interpolation."""
    rr,cc=np.nonzero(d['land'])
    x=d['extent'][0]+(cc+.5)*d['pixel'];y=d['extent'][3]-(rr+.5)*d['pixel']
    labels=np.c_[np.floor((x-origin[0])/size),np.floor((y-origin[1])/size)].astype(int)
    cells,inv=np.unique(labels,axis=0,return_inverse=True)
    lookup=np.full(d['shape'],-1,int);lookup[rr,cc]=inv
    ids=lookup[d['rows'],d['cols']]
    return cells,lookup,ids


def merge_edge_geometry(d, size, origin, cfg):
    """Pool edge regions using land geometry and test counts only, identically for all methods.

    Adjacent means original grid squares sharing a side. Disconnected edge pieces
    can use the nearest region within the configured distance. No test outcomes or
    method-specific interval availability enter this partition.
    """
    cells, lookup, test_ids = block_geometry(d, size, origin)
    k=len(cells);parent=np.arange(k)
    area=np.bincount(lookup[d['land']],minlength=k).astype(float)
    count=np.bincount(test_ids,minlength=k).astype(int)
    # Raster-center discretization may shift area by about one row/column of cells.
    full_area=(size/d['pixel'])**2
    edge=area < full_area-0.5
    boundary=d['land'] & ~binary_erosion(d['land'],border_value=0)
    edge[np.unique(lookup[boundary])]=True
    small_area=cfg['edge_min_land_fraction']*full_area
    rr,cc=np.nonzero(d['land'])
    sx=np.bincount(lookup[d['land']],weights=d['extent'][0]+(cc+.5)*d['pixel'],minlength=k)
    sy=np.bincount(lookup[d['land']],weights=d['extent'][3]-(rr+.5)*d['pixel'],minlength=k)
    neighbors=[set() for _ in range(k)]
    by_cell={tuple(c):i for i,c in enumerate(cells)}
    for i,(x,y) in enumerate(cells):
        for dx,dy in ((1,0),(-1,0),(0,1),(0,-1)):
            j=by_cell.get((x+dx,y+dy))
            if j is not None:neighbors[i].add(j)
    active=set(range(k));log=[];unmergeable=set()
    while cfg['merge_edge_blocks']:
        candidates=[i for i in active if i not in unmergeable and edge[i] and
                    (count[i]<cfg['block_min_test_count'] or area[i]<small_area)]
        if not candidates or len(active)==1:break
        i=min(candidates,key=lambda v:(count[v],area[v],v))
        adjacent=neighbors[i]&active
        possible=adjacent or (active-{i})
        def distance(j):return np.hypot(sx[i]/area[i]-sx[j]/area[j],sy[i]/area[i]-sy[j]/area[j])
        j=min(possible,key=lambda v:(distance(v),v))
        dist=distance(j)
        if not adjacent and dist>cfg['edge_merge_max_distance_blocks']*size:
            unmergeable.add(i);continue
        log.append(dict(source_region=i,recipient_region=j,centroid_distance_m=dist,
                        shared_grid_side=bool(adjacent),source_n_test=int(count[i])))
        parent[i]=j;active.remove(i)
        area[j]+=area[i];count[j]+=count[i];sx[j]+=sx[i];sy[j]+=sy[i];edge[j]|=edge[i]
        merged_neighbors=(neighbors[j]|neighbors[i])-{i,j}
        for v in merged_neighbors:
            neighbors[v].discard(i);neighbors[v].add(j)
        neighbors[j]=merged_neighbors;neighbors[i]=set()
        unmergeable.clear()
    def root(i):
        while parent[i]!=i:i=parent[i]
        return i
    roots=np.array([root(i) for i in range(k)])
    unique,new_ids=np.unique(roots,return_inverse=True)
    merged=np.full_like(lookup,-1);merged[d['land']]=new_ids[lookup[d['land']]]
    membership=pd.DataFrame(dict(original_block_x=cells[:,0],original_block_y=cells[:,1],region_id=new_ids))
    membership['original_block_west']=origin[0]+cells[:,0]*size
    membership['original_block_south']=origin[1]+cells[:,1]*size
    membership['region_n_test']=count[roots]
    membership['region_land_area_m2']=area[roots]*d['pixel']**2
    membership['region_n_original_blocks']=np.bincount(new_ids)[new_ids]
    membership['region_has_edge']=edge[roots]
    return (cells[unique],merged,new_ids[test_ids]),membership,pd.DataFrame(log)


def block_maps(d,metrics,selected,cfg,geometry):
    cells,lookup,ids=geometry;k=len(cells)
    total=np.bincount(ids,minlength=k)
    own=np.bincount(ids,weights=metrics['available'],minlength=k)
    use=selected&metrics['available'];used=np.bincount(ids,weights=use,minlength=k)
    available=np.divide(own,total,out=np.full(k,np.nan),where=total>0)
    fraction=np.divide(used,total,out=np.zeros(k),where=total>0)
    eligible=(total>=cfg['block_min_test_count'])&(used>=cfg['block_min_available_count'])&(fraction>=cfg['min_local_availability'])
    table={'region_id':np.arange(k),'anchor_block_x':cells[:,0],'anchor_block_y':cells[:,1],'n_test':total,'n_available':own.astype(int),
           'n_used':used.astype(int),'availability_pct':available*100,'performance_eligible':eligible}
    out={'test_support':total.astype(float),'used_support':used,
         'availability':available*100,'eligible':eligible,'used_fraction':fraction,
         'used_density':used/np.bincount(lookup[d['land']],minlength=k)}
    for key in ('coverage','width','interval_score'):
        summ=np.bincount(ids,weights=np.where(use,metrics[key],0.),minlength=k)
        mean=np.divide(summ,used,out=np.full(k,np.nan),where=used>0)*(100 if key=='coverage' else 1)
        table[key]=mean  # All descriptive values retained; eligibility recorded separately.
        out[key]=np.where(eligible,mean,np.nan)
    for key in out:
        a=np.full(d['shape'],np.nan);a[d['land']]=out[key][lookup[d['land']]];out[key]=a
    return out,pd.DataFrame(table)


def run_analysis(ns, overrides=None):
    cfg = dict(SETTINGS)
    if overrides:
        cfg.update(overrides)
    d = validate(ns, cfg)
    out = Path(cfg["output_directory"])
    out.mkdir(parents=True, exist_ok=True)
    bandwidths = np.unique(np.asarray(cfg["distance_bandwidth_multipliers"]) * d["h_geo"])
    blocks = np.unique(np.asarray(cfg["block_sizes_m"], float))
    origin = d["extent"][::2] if cfg["block_origin_xy"] is None else tuple(cfg["block_origin_xy"])
    if len(origin) != 2 or not np.isfinite(origin).all():
        raise ValueError("Invalid block origin.")

    print("Calibrating QR, GCQR and SLCQR at b =", bandwidths, "m; cutoff", d["effective_range"], "m")
    results = construct_intervals(d, d["test_coords"], d["lower_quantile_te"], d["upper_quantile_te"], bandwidths)
    names = list(results)
    n = len(d["y_test_np"])
    metrics = {name: metric_arrays(r["lo"], r["hi"], d["y_test_np"], d["alpha"]) for name, r in results.items()}
    # Test locations where every method gives an interval ("shared" rows of Table 1).
    common = np.logical_and.reduce([v["available"] for v in metrics.values()])

    # Table 1
    rows = []
    for name in names:
        v = metrics[name]
        for population, selection in [("available", np.ones(n, bool)), ("shared", common)]:
            use = selection & v["available"]
            row = dict(method=name, population=population, n_test=n, n_available=int(v["available"].sum()),
                       availability_pct=100 * v["available"].mean(), n_used=int(use.sum()))
            for key in ("coverage", "width", "interval_score"):
                row[key] = float(v[key][use].mean()) * (100 if key == "coverage" else 1) if use.any() else np.nan
            rows.append(row)
    table1 = pd.DataFrame(rows)
    table1.to_csv(out / "table1.csv", index=False)

    # Per test location results (Figure 7)
    np.savez_compressed(
        out / "pointwise_results.npz", method_names=np.array(names), test_coords=d["test_coords"],
        y_test=d["y_test_np"], rows=d["rows"], columns=d["cols"], common_available=common,
        **{key: np.stack([results[name][key] for name in names]) for key in ("lo", "hi", "ess", "qhat")},
        **{key: np.stack([metrics[name][key] for name in names])
           for key in ("available", "coverage", "width", "interval_score")})

    # Block means (Figures 8, A.16, A.17). The same regions are used for every method.
    block_folder = out / "blocks"
    block_folder.mkdir(exist_ok=True)
    selection = np.ones(n, bool)
    for scale in blocks:
        print(f"Block means: {scale:g} m")
        geometry, _, _ = merge_edge_geometry(d, scale, origin, cfg)
        panels = {name: block_maps(d, metrics[name], selection, cfg, geometry)[0] for name in names}
        keys = list(panels[names[0]])
        np.savez_compressed(
            block_folder / f"blocks_{scale:g}m.npz", method_names=np.array(names), land_mask=d["land"],
            transform=d["transform"], scale_m=scale,
            **{key: np.stack([panels[name][key] for name in names]) for key in keys})

    print("\nTable 1 (all available test locations)")
    print(table1.loc[table1.population.eq("available"),
                     ["method", "availability_pct", "coverage", "width", "interval_score"]]
          .round(2).to_string(index=False))
    print(f"\n{n} test locations, {int(common.sum())} with an interval from every method. Outputs: {out.resolve()}")
    return dict(results=results, metrics=metrics, table1=table1, common_available=common)


if __name__ == "__main__":
    exp1_results = run_analysis(globals())
