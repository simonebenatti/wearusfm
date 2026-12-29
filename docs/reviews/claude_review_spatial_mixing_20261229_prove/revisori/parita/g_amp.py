"""Tipi nel mixer sotto autocast bf16 (CPU come sostituto di CUDA) e scarto del gain dallo zero nei primi passi."""
from comune import *
root, man, pose = albero(QUI/"tmp/albero")
c0, sp = configurazioni(pose, piccolo=True); b = lotto(root, man, sp, ["emg2pose","capgmyo"]); m = R._prepare(b,"cpu"); st = modello(sp); vist=[]
st.tokenizer.spatial_mixer.register_forward_hook(lambda mod,a,o: vist.append((str(a[0].dtype),str(o.dtype))))
with torch.autocast("cpu", dtype=torch.bfloat16): z = st.encode(m.inp, m.visible).z
print("dtype ingresso/uscita del mixer sotto autocast bf16:", vist, "| z", z.dtype)
z.float().sum().backward(); print("dtype del gradiente del gain", st.tokenizer.spatial_mixer.gain.grad.dtype, "finito", bool(torch.isfinite(st.tokenizer.spatial_mixer.gain.grad).all()))
s1 = modello(c0); s2 = modello(sp)
with torch.autocast("cpu", dtype=torch.bfloat16), torch.no_grad(): print("z identico C0/SPATIAL sotto bf16 (gain zero):", torch.equal(s1.eval().encode(m.inp,m.visible).z, s2.eval().encode(m.inp,m.visible).z))
