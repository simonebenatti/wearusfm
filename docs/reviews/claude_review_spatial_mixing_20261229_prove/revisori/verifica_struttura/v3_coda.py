"""Finestre del loader: lunghezza = ceil(n_patch*patch*fs - 1e-9) (window_at, righe 346-350). La coda di _spatial_inputs esiste mai nel training? E quanto conta il +1e-9?"""
import math, wearusfm; print(wearusfm.__file__)
P=.025
for fs in (200.,1000.,1111.,1111.111,1259.,1926.,2000.,2048.,5120.):
    coda=senza=0
    for n in range(40,161):
        L=int(math.ceil(n*P*fs-1e-9)); k=math.floor(L/fs/P+1e-9); end=math.ceil(k*P*fs-1e-9); coda+=(end!=L or k!=n); senza+=math.floor(L/fs/P)!=n
    print(f"fs {fs}: durate 40-160 patch = 121; con coda o patch sbagliate nel codice attuale: {coda}; patch perse senza +1e-9 (mutante 32): {senza}")
