import json,glob,statistics,sys,re
d=sys.argv[1]
GEMM={'qkv_gemm','o_gemm','gate_up_gemm','down_gemm','pack_rows','unpack'}
def host(f):
    j=json.load(open(f)); out=[]
    for r in j['runs']:
        if r.get('warmup'): continue
        st=r['profile']['stages']
        tot=sum(v['ns'] for k,v in st.items() if k not in GEMM)/1e6
        g=lambda k: st[k]['ns']/1e6 if k in st else 0
        out.append((tot,g('attention'),g('bias_swiglu'),r['wall_seconds']*1e3))
    return out
res={}
for n in (4096,300):
  for hk in ('reference','fast'):
    rows=[]
    for f in sorted(glob.glob(f'{d}/speed-{hk}-{n}-r*.json')): rows+=host(f)
    if rows:
      res[(n,hk)]=[statistics.median(x[i] for x in rows) for i in range(4)]+[len(rows)]
for k,v in res.items(): print(k,'host_total %.1f attention %.1f swiglu %.1f wall %.1f  (n=%d)'%tuple(v))
for n in (4096,300):
  if (n,'reference') in res and (n,'fast') in res:
    r,f=res[(n,'reference')],res[(n,'fast')]
    print(n,'host stages faster with fast: %.1f%%'%(100*(1-f[0]/r[0])),' attention %.1f%%'%(100*(1-f[1]/r[1])))
