"""Il checkpoint `model_final.pt` protegge dal costruttore sbagliato di TEMPONet? Review del protocollo appaiato sulla posa reale, 04/12/2026.

Il training (`scripts/temponet_emg2pose.py@0c19c4b`, riga 189) costruisce `TEMPONet(..., causal=False, dropout=0.5)`; il default della classe
(`src/wearusfm/model/temponet.py@0c19c4b`, riga 123) e' `causal=True`. Il padding non ha parametri: qui si controlla se il caricamento stretto
passa in entrambi i casi e di quanto cambiano le uscite.

Ingresso finto (rumore gaussiano con deviazione 10), nessun dato di emg2pose. CPU, 512 finestre.
Uso: python controllo_costruttore_temponet.py <cartella con temponet_0c19c4b.py> <cartella con model_final.pt>
"""
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, sys.argv[1])
from temponet_0c19c4b import TEMPONet  # noqa: E402  (= git show 0c19c4bc:src/wearusfm/model/temponet.py)

torch.set_num_threads(1)
sd = torch.load(str(Path(sys.argv[2]) / "model_final.pt"), map_location="cpu", weights_only=True)
net_sd = {k[len("net."):]: v for k, v in sd.items() if k.startswith("net.")}
mu, sg = sd["mu"], sd["sd"]
models = {}
for causal in (False, True):
    m = TEMPONet(in_channels=16, window=256, out_dim=20, causal=causal, dropout=0.5)
    res = m.load_state_dict(net_sd, strict=True)
    models[causal] = m.eval()
    print(f"causal={causal}: caricamento stretto ->", res)
g = torch.Generator().manual_seed(1)
x = torch.randn(512, 16, 256, generator=g) * 10.0
with torch.no_grad():
    a = models[False](x) * sg + mu
    b = models[True](x) * sg + mu
    c = models[False](x.flip(1)) * sg + mu
deg = 180.0 / np.pi
d = (a - b).abs() * deg
print("uscite in gradi, causal=False contro causal=True (stessi pesi, stessi ingressi): differenza assoluta media", round(float(d.mean()), 3),
      "| massima", round(float(d.max()), 3))
print("canali in ordine inverso (accettato senza errori): differenza assoluta media in gradi", round(float(((a - c).abs() * deg).mean()), 3))
try:
    models[False](x.permute(0, 2, 1))
    print("ingresso (B, 256, 16) senza permute: accettato")
except Exception as exc:  # noqa: BLE001
    print("ingresso (B, 256, 16) senza permute: rifiutato ->", str(exc)[:100])
print("Lettura: il caricamento stretto non distingue i due costruttori ne' l'ordine dei canali; li distingue solo il confronto delle uscite con")
print("un riferimento costruito dal codice originale. Rumore finto: i gradi di differenza dicono solo che l'effetto non e' piccolo.")
