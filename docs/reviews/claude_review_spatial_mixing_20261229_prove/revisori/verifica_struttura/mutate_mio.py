"""Applica un mutante alla copia mut/src (ripartendo sempre da mut/orig). uso: mutate.py ID | --list"""
import sys, shutil
from pathlib import Path
B = Path("/Users/simonebenatti/wearusfm_local/review_spatial_20261229/verifica_struttura/mut")
SM, FM, CR, RUN, CC, PT = ("wearusfm/model/spatial_mixing.py", "wearusfm/model/fm.py", "wearusfm/harness/channel_readout.py",
    "wearusfm/training/run.py", "wearusfm/harness/checkpoint_config.py", "wearusfm/model/patch_tokens.py")
USE = "use = valid[..., None] & available[neighbors] & available[:, None, :]"
CALL = "mixed = self.tokenizer.spatial_mixer(x[:, :end], available[:, :end], inp.sets, offset)"
OLD_ENC = '''from wearusfm.model.fm import Encoded
    from wearusfm.model.perceiver import offsets_from_counts
    tokens, patch_valid, time_valid = model.tokenizer(inp.signals, inp.fs)
    vis = patch_valid & inp.qc_valid[:, None]
    ids = model.identity(inp.codes, None)
    local = model.local(tokens + ids[:, None, :], inp.sets, vis)
    offsets = offsets_from_counts(inp.counts)
    lat = model.pool(local, offsets, vis)
    per_sample = torch.stack([vis[a:b].any(dim=0) for a, b in zip(offsets[:-1].tolist(), offsets[1:].tolist())])
    key_tv = time_valid & per_sample
    enc = Encoded(local, model.backbone(lat, key_tv), key_tv, ids, patch_valid, vis)'''
M = {
"01_ignora_available_vicino": (SM, [(USE, "use = (valid[..., None] & available[:, None, :]).expand(-1, -1, x.shape[1])")]),
"02_ignora_available_destinazione": (SM, [(USE, "use = valid[..., None] & available[neighbors]")]),
"03_somma_invece_di_media": (SM, [("diff.sum(dim=1) / use.sum(dim=1).clamp_min(1).to(x.dtype)", "diff.sum(dim=1)")]),
"04_senza_distanza": (SM, [("metric & ((dist - 1).abs() <= 1e-5) &", "metric &")]),
"05_senza_tipo_coppia": (SM, [("valid = metric & ((dist", "valid = ((dist")]),
"06a_offset_sempre_zero": (FM, [("inp.sets, offset)\n            signals", "inp.sets, 0)\n            signals")]),
"06b_offset_avanza_di_1": (FM, [("            offset += count\n        return signals", "            offset += count - 1\n        return signals")]),
"07_mescola_anche_coda": (FM, [("end = math.ceil(patches * patch_s * fs - 1e-9)", "end = x.shape[-1]")]),
"08_non_azzera_nascosti": (FM, [("                x = x.masked_fill(~keep, 0.)\n", "")]),
"09_maschera_dopo_mixing": (FM, [("                x = x.masked_fill(~keep, 0.)\n                available = available & keep\n", ""),
      (CALL, CALL + "\n            if visible is not None:\n                mixed = mixed.masked_fill(~keep[:, :end], 0.)")]),
"09b_available_senza_maschera": (FM, [("                available = available & keep\n", "")]),
"10_gain_scambiati": (SM, [("torch.where(grid, scale[1], scale[0])", "torch.where(grid, scale[0], scale[1])")]),
"11_senza_tanh": (SM, [("torch.tanh(self.gain)", "self.gain")]),
"12_solo_3_colonne": (SM, [("slice(1, 5)", "slice(1, 4)")]),
"13_teacher_salta_mixing": (FM, [("if self.tokenizer.spatial_mixer is not None:", "if self.tokenizer.spatial_mixer is not None and visible is not None:")]),
"14_readout_vecchio_percorso": (CR, [("enc = model.encode(inp)", OLD_ENC)]),
"15_config_to_dict_non_cancella": (RUN, [('    if not cfg.model.spatial_mixing:\n        del value["model"]["spatial_mixing"]\n', "")]),
"16_confini_float32": (FM, [("np.ceil(np.arange(vis.shape[1] + 1) * patch_s * f - 1e-9)", "np.ceil(np.arange(vis.shape[1] + 1, dtype=np.float32) * np.float32(patch_s) * np.float32(f) - np.float32(1e-9))")]),
"17_tolleranza_0.5": (SM, [("<= 1e-5", "<= 0.5")]),
"18_denominatore_senza_maschera": (SM, [("use.sum(dim=1).clamp_min(1)", "valid.sum(dim=1)[:, None].clamp_min(1)")]),
# aggiunti
"19_segno_invertito": (SM, [("x[:, None, :] - x[neighbors]", "x[neighbors] - x[:, None, :]")]),
"20_qc_ignorato": (FM, [("available = inp.qc_valid[rows, None].expand_as(x)", "available = torch.ones_like(x, dtype=torch.bool)")]),
"21_qc_ignorato_solo_studente": (FM, [("available = available & keep", "available = keep")]),
"22_indice_senza_offset": (SM, [('sets["index"][rows] - offset', 'sets["index"][rows]')]),
"23_coda_scartata": (FM, [("signals.append(mixed if end == x.shape[-1] else torch.cat((mixed, x[:, end:]), dim=-1))", "signals.append(mixed)")]),
"24_nove_colonne_EQUIVALENTE": (SM, [("slice(1, 5)", "slice(1, 9)")]),
"25_gain_staccato_dal_grafo": (SM, [("torch.tanh(self.gain)", "torch.tanh(self.gain.detach())")]),
"26_gain_init_0.01": (SM, [("torch.zeros(2)", "torch.full((2,), 0.01)")]),
"27_gain_init_consuma_rng": (SM, [("torch.zeros(2)", "0. * torch.randn(2)")]),
"28_senza_controllo_se_stesso": (SM, [("        valid = valid & (idx != torch.arange(n, device=x.device)[:, None])\n", "")]),
"29_senza_limite_superiore_indice": (SM, [("& (idx < n)\n", "\n"), ("x = ", "x = ") if False else ("neighbors = idx.masked_fill(~valid, 0)", "neighbors = idx.masked_fill(~valid, 0).clamp_max(n - 1)")]),
"30_senza_limite_inferiore_indice": (SM, [("& (idx >= 0) ", "")]),
"31_salta_mixer_se_senza_archi": (SM, [("        neighbors = idx.masked_fill", "        if not valid.any():\n            return x\n        neighbors = idx.masked_fill")]),
"32_fine_con_floor_senza_eps": (FM, [("patches = math.floor(x.shape[-1] / fs / patch_s + 1e-9)", "patches = math.floor(x.shape[-1] / fs / patch_s)")]),
"33_griglia_se_tutte_le_coppie": (SM, [("(kind == PAIR_GRID).any(dim=1)", "(kind == PAIR_GRID).all(dim=1)")]),
"34_gain_unico_medio": (SM, [("torch.where(grid, scale[1], scale[0])", "torch.where(grid, scale.mean(), scale.mean())")]),
"35_guardia_delta_assente": (FM, [('        if self.spatial_mixing and self.temporal_delta:\n            raise ValueError("spatial_mixing e temporal_delta sono prove separate")\n', "")]),
"36_checkpoint_config_senza_flag": (CC, [('("temporal_delta", "spatial_mixing")', '("temporal_delta",)')]),
"37_contesto_visibile_solo_primo_vicino": (SM, [("slice(1, 5)", "slice(1, 2)")]),
"38_mascheratura_fine_patch": (FM, [("right=True) - 1\n", "right=False) - 1\n")]),
"39_gain_a_tasso_zero_buffer": (SM, [("self.gain = nn.Parameter(torch.zeros(2))", 'self.register_buffer("gain", torch.zeros(2))')]),
"40_clamp_vicini_maggiori_di_1_soltanto": (SM, [("(dist - 1).abs() <= 1e-5", "dist <= 1 + 1e-5")]),
}
def apply(name):
    for d in (B/"orig").rglob("*.py"):
        rel = d.relative_to(B/"orig"); t = B/"src"/rel
        if d.read_bytes() != t.read_bytes(): shutil.copyfile(d, t)
    if name == "none": return
    f, subs = M[name]; p = B/"src"/f; s = p.read_text()
    for a, b in subs:
        assert s.count(a) == 1, (name, a, s.count(a))
        s = s.replace(a, b)
    p.write_text(s); compile(s, str(p), "exec")
if sys.argv[1] == "--list": print("\n".join(M))
elif sys.argv[1] == "--check": [apply(k) for k in M]; apply("none"); print(len(M), "ok")
else: apply(sys.argv[1])
