#!/bin/bash
# Review del recupero C0 (GPT fc113746), 27/12/2026. SOLA LETTURA, dal nodo di login.
# 1) Censimento degli ultimi accessi con il solo stat (nessun file aperto) di tutti i file che il training di C0 legge:
#    sessioni di pretraining con peso positivo, sulle due radici, come nel censimento di GPT del 26/12.
# 2) Prova A CAMPIONE della nuova scansione degli ingressi: le funzioni _sample e _inspect del modulo candidato
#    scripts/release/contrastive_c0_inputs.py (incluso qui in base64, sha256 bfd0d849b1a4dc5d146503c0f1c22f603942d020d8edac082d91c5b697829c58) sulle sole sessioni
#    che la scansione stessa campiona (al piu' 3 per dataset). Sorgenti di training dal checkout del 16/12
#    (stessa impronta 3227df87 del candidato). Nessun file scritto, nessun job, niente bytecode.
# Uso dal Mac: ssh -o BatchMode=yes -o ProxyCommand=none -o ConnectTimeout=20 leonardo 'bash -ls' < questo_file
W=/leonardo_work/IscrB_WearUsFM
OLD="$W/wearusfm_campaigns/contrastive-extension-20261216"
echo "ora del cluster: $(date '+%d/%m/%Y %H:%M:%S %Z')"
echo "checkout usato per i sorgenti di training: $(git -C "$OLD" rev-parse HEAD)"
module purge >/dev/null 2>&1
module load profile/deeplrn >/dev/null 2>&1
module load cineca-ai/4.3.0 >/dev/null 2>&1
source "$W/venv_wearusfm/bin/activate"
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
cd "$OLD" || exit 9
export PYTHONPATH="$OLD/src:$OLD/scripts${PYTHONPATH:+:$PYTHONPATH}"
timeout 500 python3 -B - <<'PY'
import base64, contextlib, hashlib, io, os, sys, time, types
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

B64 = "IiIiUmVhZC1vbmx5LCBjb21wdXRlLW5vZGUgaW5wdXQgY2hlY2sgZm9yIHRoZSByZXBsYWNlbWVudCBDMCAxOSw2MTggLT4gMzksMjM3LgoKT25lIHBhc3MgaW4gbWFuaWZlc3Qgb3JkZXIsIHdpdGggYm91bmRlZCBJL08gY29uY3VycmVuY3kuIEF1dGhlbnRpY2F0ZSBtZXRhZGF0YSBhbmQKY2hlY2sgZXZlcnkgZWxpZ2libGUgTlBZIGhlYWRlciBhbmQgbGVuZ3RoLiBPbmx5IHRoZSBkZXRlcm1pbmlzdGljIHNhbXBsZSByZWFkcwpwYXlsb2FkIHNsaWNlcy4gTmVpdGhlciB0aGlzIG5vciBhIHN1Y2Nlc3NmdWwgcnVuIGNlcnRpZmllcyBmdXR1cmUgYXZhaWxhYmlsaXR5LgpUaGUgY2FsbGluZyBjb250cm9sbGVyIG93bnMgdGhlIGRlYWRsaW5lIGZvciB0aGUgZW50aXJlIGNoZWNrLgoiIiIKZnJvbSBjb2xsZWN0aW9ucyBpbXBvcnQgQ291bnRlciwgZGVmYXVsdGRpY3QKZnJvbSBjb25jdXJyZW50LmZ1dHVyZXMgaW1wb3J0IFRocmVhZFBvb2xFeGVjdXRvcgppbXBvcnQgaGFzaGxpYgppbXBvcnQganNvbgppbXBvcnQgbWF0aAppbXBvcnQgb3MKZnJvbSBwYXRobGliIGltcG9ydCBQYXRoCmltcG9ydCBzdGF0CmltcG9ydCB0aW1lCgppbXBvcnQgbnVtcHkgYXMgbnAKCmZyb20gcmVsZWFzZSBpbXBvcnQgY29udHJhc3RpdmVfZXh0ZW5zaW9uX2pvYnMgYXMgam9icwpmcm9tIHdlYXJ1c2ZtLmRhdGEgaW1wb3J0IHBvc2VfdGFyZ2V0cyBhcyBQVAoKUEVSX0RBVEFTRVQgPSAzCkNIVU5LID0gNjQgKiAxMDI0CldPUktFUlMgPSA4CgoKZGVmIF9kaWdlc3Qob2JqKToKICAgIHJldHVybiBoYXNobGliLnNoYTI1Nihqc29uLmR1bXBzKG9iaiwgc29ydF9rZXlzPVRydWUsIHNlcGFyYXRvcnM9KCIsIiwgIjoiKSkuZW5jb2RlKCkpLmhleGRpZ2VzdCgpCgoKZGVmIF9rZXkocm93KToKICAgIHJldHVybiBfZGlnZXN0KFtyb3dbImRhdGFzZXQiXSwgcm93WyJzdWJqZWN0Il0sIHJvd1sic2Vzc2lvbiJdXSkKCgpkZWYgX3NhbXBsZShyb3dzKToKICAgIGdyb3VwcyA9IGRlZmF1bHRkaWN0KGxpc3QpCiAgICBmb3Igcm93IGluIHJvd3M6CiAgICAgICAgZ3JvdXBzW3Jvd1siZGF0YXNldCJdXS5hcHBlbmQoX2tleShyb3cpKQogICAgcmV0dXJuIHtrZXkgZm9yIGdyb3VwIGluIGdyb3Vwcy52YWx1ZXMoKSBmb3Iga2V5IGluIHNvcnRlZChncm91cClbOlBFUl9EQVRBU0VUXX0KCgpkZWYgX3Byb2JlKHN0cmVhbSwgb2Zmc2V0LCBzaXplKToKICAgICIiIlJlYWQgZGlzam9pbnQgaGVhZCwgbWlkZGxlIGFuZCB0YWlsIHNsaWNlcywgb3IgdGhlIHdob2xlIHBheWxvYWQgaWYgc21hbGwuIiIiCiAgICBzdGFydCA9IHRpbWUubW9ub3RvbmljKCkKICAgIHJhbmdlcyA9IFsoMCwgc2l6ZSldIGlmIHNpemUgPD0gMyAqIENIVU5LIGVsc2UgWyhpLCBDSFVOSykgZm9yIGkgaW4gKDAsIChzaXplIC0gQ0hVTkspIC8vIDIsIHNpemUgLSBDSFVOSyldCiAgICBkaWdlc3QgPSBoYXNobGliLnNoYTI1NigpCiAgICBmb3IgcG9zLCBsZW5ndGggaW4gcmFuZ2VzOgogICAgICAgIHN0cmVhbS5zZWVrKG9mZnNldCArIHBvcykKICAgICAgICBkYXRhID0gc3RyZWFtLnJlYWQobGVuZ3RoKQogICAgICAgIGlmIGxlbihkYXRhKSAhPSBsZW5ndGg6CiAgICAgICAgICAgIHJhaXNlIFZhbHVlRXJyb3IoZiJ7c3RyZWFtLm5hbWV9OiBzaG9ydCBwYXlsb2FkIHJlYWQgYXQge3Bvc30iKQogICAgICAgIGRpZ2VzdC51cGRhdGUoZGF0YSkKICAgIHJldHVybiB7InJhbmdlcyI6IFtsaXN0KHIpIGZvciByIGluIHJhbmdlc10sICJwYXlsb2FkX3NhbXBsZV9zaGEyNTYiOiBkaWdlc3QuaGV4ZGlnZXN0KCksICJyZWFkX3MiOiB0aW1lLm1vbm90b25pYygpIC0gc3RhcnR9CgoKZGVmIF9hcnJheShwYXRoLCBkdHlwZSwgc2FtcGxlKToKICAgIHN0YXJ0ID0gdGltZS5tb25vdG9uaWMoKQogICAgIyBEbyBub3QgbWFwIHRoZSBwYXlsb2FkLiBmc3RhdCBvbiB0aGUgb3BlbiBmZCBjb3ZlcnMgdGhlIG9sZCBzdGF0IGNoZWNrLgogICAgIyBPX05PTkJMT0NLIHByZXZlbnRzIHdhaXRpbmcgZm9yIGEgd3JpdGVyIGlmIGEgcGF0aCByZXNvbHZlcyB0byBhIEZJRk8uCiAgICAjIEF2b2lkIGEgZmlsZXN5c3RlbS1zaXplZCBkZWZhdWx0IGJ1ZmZlciBwZXIgc2Vzc2lvbiBvbiBMdXN0cmUuIFN0YW5kYXJkCiAgICAjIHNjYWxhciBOUFkgaGVhZGVycyBmaXQgaW4gMTI4IGJ5dGVzLiBMYXJnZSBwcm9iZSByZWFkcyBieXBhc3MgdGhpcyBidWZmZXIuCiAgICB3aXRoIG9wZW4ocGF0aCwgInJiIiwgYnVmZmVyaW5nPTEyOCwgb3BlbmVyPV9ub25ibG9ja2luZykgYXMgc3RyZWFtOgogICAgICAgIGluZm8gPSBvcy5mc3RhdChzdHJlYW0uZmlsZW5vKCkpCiAgICAgICAgaWYgbm90IHN0YXQuU19JU1JFRyhpbmZvLnN0X21vZGUpIG9yIGluZm8uc3Rfc2l6ZSA8PSAwOgogICAgICAgICAgICByYWlzZSBWYWx1ZUVycm9yKGYidHJhaW5pbmcgaW5wdXQgbWlzc2luZyBvciBlbXB0eToge3BhdGh9IikKICAgICAgICB2ZXJzaW9uID0gbnAubGliLmZvcm1hdC5yZWFkX21hZ2ljKHN0cmVhbSkKICAgICAgICBpZiB2ZXJzaW9uID09ICgxLCAwKToKICAgICAgICAgICAgc2hhcGUsIGZvcnRyYW4sIGFjdHVhbCA9IG5wLmxpYi5mb3JtYXQucmVhZF9hcnJheV9oZWFkZXJfMV8wKHN0cmVhbSkKICAgICAgICBlbGlmIHZlcnNpb24gaW4gKCgyLCAwKSwgKDMsIDApKToKICAgICAgICAgICAgIyBWZXJzaW9uIDMgZGlmZmVycyBvbmx5IGluIHRoZSBlbmNvZGluZyBvZiBmaWVsZCBuYW1lcy4gVGhlc2UgYXJlCiAgICAgICAgICAgICMgcGxhaW4gbnVtZXJpYyBhcnJheXMgd2l0aCBBU0NJSSBkdHlwZSBkZXNjcmlwdG9ycywgbmV2ZXIgcmVjb3Jkcy4KICAgICAgICAgICAgc2hhcGUsIGZvcnRyYW4sIGFjdHVhbCA9IG5wLmxpYi5mb3JtYXQucmVhZF9hcnJheV9oZWFkZXJfMl8wKHN0cmVhbSkKICAgICAgICBlbHNlOgogICAgICAgICAgICByYWlzZSBWYWx1ZUVycm9yKGYie3BhdGh9OiB1bnN1cHBvcnRlZCBOUFkgdmVyc2lvbiB7dmVyc2lvbn0iKQogICAgICAgIGlmIGFjdHVhbCAhPSBucC5kdHlwZShkdHlwZSkgb3Igbm90IHNoYXBlIG9yIG1pbihzaGFwZSkgPD0gMDoKICAgICAgICAgICAgcmFpc2UgVmFsdWVFcnJvcihmIntwYXRofTogd3JvbmcgZHR5cGUgb3IgZW1wdHkgc2hhcGUge2FjdHVhbH0sIHtzaGFwZX0iKQogICAgICAgIG9mZnNldCA9IHN0cmVhbS50ZWxsKCkKICAgICAgICBzaXplID0gbWF0aC5wcm9kKHNoYXBlKSAqIGFjdHVhbC5pdGVtc2l6ZQogICAgICAgIGlmIG9mZnNldCArIHNpemUgIT0gaW5mby5zdF9zaXplOgogICAgICAgICAgICByYWlzZSBWYWx1ZUVycm9yKGYie3BhdGh9OiBOUFkgbGVuZ3RoIGRpZmZlcnMgZnJvbSBoZWFkZXIiKQogICAgICAgIGhlYWRlciA9IHsibmFtZSI6IHBhdGgubmFtZSwgInZlcnNpb24iOiBsaXN0KHZlcnNpb24pLCAiZHR5cGUiOiBhY3R1YWwuc3RyLCAic2hhcGUiOiBsaXN0KHNoYXBlKSwKICAgICAgICAgICAgICAgICAgImZvcnRyYW4iOiBmb3J0cmFuLCAib2Zmc2V0Ijogb2Zmc2V0LCAiYnl0ZXMiOiBpbmZvLnN0X3NpemV9CiAgICAgICAgcHJvYmUgPSBfcHJvYmUoc3RyZWFtLCBvZmZzZXQsIHNpemUpIGlmIHNhbXBsZSBlbHNlIE5vbmUKICAgIGlmIHNhbXBsZToKICAgICAgICBwcm9iZS51cGRhdGUoaGVhZGVyLCBlbGFwc2VkX3M9dGltZS5tb25vdG9uaWMoKSAtIHN0YXJ0KQogICAgcmV0dXJuIGhlYWRlciwgcHJvYmUKCgpkZWYgX25vbmJsb2NraW5nKHBhdGgsIGZsYWdzKToKICAgIHJldHVybiBvcy5vcGVuKHBhdGgsIGZsYWdzIHwgb3MuT19OT05CTE9DSykKCgpkZWYgX2luc3BlY3QoaW5kZXgsIHJvdywgcG9zZV9yb290LCBzYW1wbGUpOgogICAgZm9sZGVyID0gaW5kZXgucGF0aF9vZihyb3cpICAjIHRyYWluaW5nIHByaW9yaXR5LCBpbmNsdWRpbmcgc3ViamVjdC1sZXZlbCBDYXBnTXlvCiAgICB3aXRoIG9wZW4oZm9sZGVyIC8gIm1ldGFkYXRhLmpzb24iLCAicmIiLCBvcGVuZXI9X25vbmJsb2NraW5nKSBhcyBzdHJlYW06CiAgICAgICAgaWYgbm90IHN0YXQuU19JU1JFRyhvcy5mc3RhdChzdHJlYW0uZmlsZW5vKCkpLnN0X21vZGUpOgogICAgICAgICAgICByYWlzZSBWYWx1ZUVycm9yKGYie2ZvbGRlcn06IG1ldGFkYXRhLmpzb24gbXVzdCBiZSBhIHJlZ3VsYXIgZmlsZSIpCiAgICAgICAgcmF3ID0gc3RyZWFtLnJlYWQoKQogICAgaWYgaGFzaGxpYi5zaGEyNTYocmF3KS5oZXhkaWdlc3QoKSAhPSByb3dbInNpZGVjYXJfc2hhMjU2Il06CiAgICAgICAgcmFpc2UgVmFsdWVFcnJvcihmIntmb2xkZXJ9OiBtZXRhZGF0YS5qc29uIGRpZmZlcnMgZnJvbSBtYW5pZmVzdCIpCiAgICBtZXRhID0ganNvbi5sb2FkcyhyYXcpCiAgICBlbWcsIHByb2JlID0gX2FycmF5KGZvbGRlciAvICJkYXRhX2ludDE2Lm5weSIsIG5wLmludDE2LCBzYW1wbGUpCiAgICBoZWFkZXJzLCBwcm9iZXMgPSBbZW1nXSwgW3Byb2JlXQogICAgc2hhcGUgPSBlbWdbInNoYXBlIl0KICAgICMgc2NyaXB0cy9idWlsZF9tYW5pZmVzdC5weTogbl9zYW1wbGVzIGlzIHRyaWFscyAqIHRpbWUgaW4gdGhlIDMtRCBjYXNlLgogICAgaWYgKGxlbihzaGFwZSkgbm90IGluICgyLCAzKSBvciBzaGFwZVstMV0gIT0gcm93WyJuX2NoYW5uZWxzIl0KICAgICAgICAgICAgb3IgbWF0aC5wcm9kKHNoYXBlWzotMV0pICE9IHJvd1sibl9zYW1wbGVzIl0KICAgICAgICAgICAgb3IgKGxlbihzaGFwZSkgPT0gMyBhbmQgc2hhcGVbMF0gIT0gcm93WyJuX3NlZ21lbnRzIl0pCiAgICAgICAgICAgIG9yICgic2hhcGUiIGluIG1ldGEgYW5kIHNoYXBlICE9IG1ldGFbInNoYXBlIl0pKToKICAgICAgICByYWlzZSBWYWx1ZUVycm9yKGYie2ZvbGRlcn06IEVNRyBzaGFwZSBkaWZmZXJzIGZyb20gbWFuaWZlc3Qgb3IgbWV0YWRhdGEiKQogICAgaWYgUFQuUG9zZVN0b3JlLmFwcGxpZXMocm93KToKICAgICAgICBpZiBsZW4oc2hhcGUpICE9IDIgb3IgZmxvYXQobWV0YVsibmF0aXZlX2ZzX2h6Il0pICE9IFBULk5BVElWRV9GU19IWjoKICAgICAgICAgICAgcmFpc2UgVmFsdWVFcnJvcihmIntmb2xkZXJ9OiBwb3NlIHJlcXVpcmVzIGNvbnRpbnVvdXMgbmF0aXZlLXJhdGUgRU1HIikKICAgICAgICB0YXJnZXQgPSBQVC5wb3NlX2Rpcihwb3NlX3Jvb3QsIGZvbGRlcikKICAgICAgICBuID0gc2hhcGVbMF0gLy8gUFQuQkxPQ0sgICMgaW5nZXN0IGRpc2NhcmRzIHRoZSBsYXN0IGluY29tcGxldGUgYmxvY2sKICAgICAgICBmb3IgbmFtZSwgZHR5cGUsIGV4cGVjdGVkIGluICgoUFQuUE9TRV9GSUxFLCBucC5mbG9hdDE2LCAobiwgUFQuTl9KT0lOVFMpKSwKICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAgICAoUFQuVkFMSURfRklMRSwgbnAuYm9vbF8sIChuLCkpKToKICAgICAgICAgICAgaGVhZGVyLCBwcm9iZSA9IF9hcnJheSh0YXJnZXQgLyBuYW1lLCBkdHlwZSwgc2FtcGxlKQogICAgICAgICAgICBpZiB0dXBsZShoZWFkZXJbInNoYXBlIl0pICE9IGV4cGVjdGVkOgogICAgICAgICAgICAgICAgcmFpc2UgVmFsdWVFcnJvcihmInt0YXJnZXQgLyBuYW1lfTogZXhwZWN0ZWQgc2hhcGUge2V4cGVjdGVkfSIpCiAgICAgICAgICAgIGhlYWRlcnMuYXBwZW5kKGhlYWRlcikKICAgICAgICAgICAgcHJvYmVzLmFwcGVuZChwcm9iZSkKICAgIHJldHVybiBmb2xkZXIsIGhlYWRlcnMsIHByb2JlcwoKCmRlZiBjaGVja19pbnB1dHMoYXJtLCBlbmQpOgogICAgIiIiU2FtZSBwaW5zLCBlbGlnaWJpbGl0eSBhbmQgcm9vdHMgYXMgY29udHJhc3RpdmVfZXh0ZW5zaW9uX2pvYnMuY2hlY2tfaW5wdXRzLiIiIgogICAgaWYgYXJtICE9ICJDMCIgb3IgdHlwZShlbmQpIGlzIG5vdCBpbnQgb3IgZW5kICE9IDM5MjM3OgogICAgICAgIHJhaXNlIFZhbHVlRXJyb3IoImlucHV0IHJlY292ZXJ5IG9ubHkgZm9yIEMwLTM5MjM3IikKICAgIGlmIG5vdCBvcy5lbnZpcm9uLmdldCgiU0xVUk1fSk9CX0lEIiwgIiIpLmlzZGlnaXQoKToKICAgICAgICByYWlzZSBWYWx1ZUVycm9yKCJjb21wdXRlIGFsbG9jYXRpb24gcmVxdWlyZWQgZm9yIGlucHV0IHJlY292ZXJ5IikKICAgIGZyb20gd2VhcnVzZm0udHJhaW5pbmcucnVuIGltcG9ydCBsb2FkX2luZGV4CgogICAgc3RhcnRlZCA9IHRpbWUubW9ub3RvbmljKCkKICAgIGNmZyA9IGpvYnMucmVjaXBlKGFybSwgZW5kKQogICAgaGlzdG9yeSA9IGpvYnMucmVhZChqb2JzLm9sZC5ISVNUT1JJQ0FMIC8gImJlbmNobWFya19DMC5qb2IuanNvbiIpCiAgICBpbnB1dHMgPSBoaXN0b3J5WyJpbnB1dHMiXQogICAgcG9zZV9yb290ID0gUGF0aChjZmdbImxvYWRlciJdWyJwb3NlX3Jvb3QiXSkKICAgIGlmIChzZXQoaW5wdXRzKSAhPSB7Im1hbmlmZXN0IiwgIndpbmRvd19zZWNvbmRzIiwgInBvc2Vfc3RhdHMiLCAic2NhbGVzIn0KICAgICAgICAgICAgb3IgUGF0aChpbnB1dHNbInBvc2Vfc3RhdHMiXVsicGF0aCJdKSAhPSBwb3NlX3Jvb3QgLyBQVC5TVEFUU19GSUxFKToKICAgICAgICByYWlzZSBWYWx1ZUVycm9yKCJ1bmV4cGVjdGVkIGZyb3plbiBpbnB1dCBzZXQgb3IgcG9zZSByb290IikKICAgIGZvciBpdGVtIGluIGlucHV0cy52YWx1ZXMoKToKICAgICAgICBpZiBqb2JzLmlkZW50aXR5KFBhdGgoaXRlbVsicGF0aCJdKSlbInNoYTI1NiJdICE9IGl0ZW1bInNoYTI1NiJdOgogICAgICAgICAgICByYWlzZSBWYWx1ZUVycm9yKGYiaW5wdXQgZmlsZSBkaWZmZXJzOiB7aXRlbVsncGF0aCddfSIpCiAgICByb290cyA9IFtQYXRoKHApIGZvciBwIGluIGhpc3RvcnlbInJvb3RzIl1dCiAgICBpbmRleCA9IGxvYWRfaW5kZXgoUGF0aChpbnB1dHNbIm1hbmlmZXN0Il1bInBhdGgiXSksIHJvb3RzLCBjZmdbImRhdGFzZXRzIl0sIGNmZ1sibmVzdGVkIl0pCiAgICByb3dzID0gW3IgZm9yIHIsIHcgaW4gemlwKGluZGV4LnJvd3MsIGluZGV4LndlaWdodHMsIHN0cmljdD1UcnVlKSBpZiB3ID4gMF0KICAgIHNlbGVjdGVkID0gX3NhbXBsZShyb3dzKQogICAgcG9zZXMgPSBzdW0oUFQuUG9zZVN0b3JlLmFwcGxpZXMocikgZm9yIHIgaW4gcm93cykKICAgIGlmIG5vdCBwb3NlczoKICAgICAgICByYWlzZSBWYWx1ZUVycm9yKCJubyBlbGlnaWJsZSBwb3NlIHNlc3Npb25zIikKCiAgICBkZWYgaW5zcGVjdChyb3cpOgogICAgICAgIGtleSA9IF9rZXkocm93KQogICAgICAgIHRyeToKICAgICAgICAgICAgZm9sZGVyLCBoZWFkZXJzLCBwcm9iZXMgPSBfaW5zcGVjdChpbmRleCwgcm93LCBwb3NlX3Jvb3QsIGtleSBpbiBzZWxlY3RlZCkKICAgICAgICBleGNlcHQgKE9TRXJyb3IsIEVPRkVycm9yLCBWYWx1ZUVycm9yLCBLZXlFcnJvcikgYXMgZXhjOgogICAgICAgICAgICByYWlzZSBWYWx1ZUVycm9yKGYie3Jvd1snZGF0YXNldCddfSBzZXNzaW9uIHtrZXl9OiB7ZXhjfSIpIGZyb20gZXhjCiAgICAgICAgcmVjb3JkID0gW2tleSwgc3RyKGZvbGRlciksIHJvd1sic2lkZWNhcl9zaGEyNTYiXSwgaGVhZGVyc10KICAgICAgICByZXR1cm4gX2RpZ2VzdChyZWNvcmQpLCBwcm9iZXMgaWYga2V5IGluIHNlbGVjdGVkIGVsc2UgTm9uZQoKICAgIHNjYW5fc3RhcnQgPSB0aW1lLm1vbm90b25pYygpCiAgICBpbnZlbnRvcnkgPSBoYXNobGliLnNoYTI1NigpCiAgICBzYW1wbGVzID0gW10KICAgIHdpdGggVGhyZWFkUG9vbEV4ZWN1dG9yKG1heF93b3JrZXJzPVdPUktFUlMpIGFzIHBvb2w6CiAgICAgICAgZm9yIHJvdywgKGRpZ2VzdCwgcHJvYmVzKSBpbiB6aXAocm93cywgcG9vbC5tYXAoaW5zcGVjdCwgcm93cyksIHN0cmljdD1UcnVlKToKICAgICAgICAgICAgaW52ZW50b3J5LnVwZGF0ZShieXRlcy5mcm9taGV4KGRpZ2VzdCkpCiAgICAgICAgICAgIGlmIHByb2JlczoKICAgICAgICAgICAgICAgIHNhbXBsZXMuYXBwZW5kKHsiZGF0YXNldCI6IHJvd1siZGF0YXNldCJdLCAic2Vzc2lvbl9zaGEyNTYiOiBfa2V5KHJvdyksICJhcnJheXMiOiBwcm9iZXN9KQogICAgcmV0dXJuIHsic2Vzc2lvbnMiOiBsZW4ocm93cyksICJwb3NlX3Nlc3Npb25zIjogcG9zZXMsICJhcnJheXMiOiBsZW4ocm93cykgKyAyICogcG9zZXMsCiAgICAgICAgICAgICJzZXNzaW9uc19ieV9kYXRhc2V0IjogZGljdChDb3VudGVyKHJbImRhdGFzZXQiXSBmb3IgciBpbiByb3dzKSksCiAgICAgICAgICAgICJpbnB1dHNfc2hhMjU2Ijoge2s6IHZbInNoYTI1NiJdIGZvciBrLCB2IGluIGlucHV0cy5pdGVtcygpfSwKICAgICAgICAgICAgIm1ldGFkYXRhX2FuZF9oZWFkZXJfaW52ZW50b3J5X3NoYTI1NiI6IGludmVudG9yeS5oZXhkaWdlc3QoKSwKICAgICAgICAgICAgInNhbXBsaW5nIjogeyJtZXRob2QiOiAibG93ZXN0X3Nlc3Npb25fc2hhMjU2X3Blcl9kYXRhc2V0IiwgImxpbWl0IjogUEVSX0RBVEFTRVQsCiAgICAgICAgICAgICAgICAgICAgICAgICAiY2h1bmtfYnl0ZXMiOiBDSFVOSywgInNlc3Npb25zIjogc2FtcGxlc30sCiAgICAgICAgICAgICJ3b3JrZXJzIjogV09SS0VSUywgInNjYW5fcyI6IHRpbWUubW9ub3RvbmljKCkgLSBzY2FuX3N0YXJ0LAogICAgICAgICAgICAiZWxhcHNlZF9zIjogdGltZS5tb25vdG9uaWMoKSAtIHN0YXJ0ZWR9Cg=="
src = base64.b64decode(B64)
print("sha256 del modulo candidato:", hashlib.sha256(src).hexdigest())
U = os.environ.get("USER", "")
def clean(s):
    return str(s).replace(U, "<utente>") if U else str(s)
def day(ts):
    return time.strftime("%Y-%m-%d", time.localtime(ts))
def full(ts):
    return time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(ts))
def root_of(p):
    return "WORK" if str(p).startswith("/leonardo_work") else "SCRATCH"

t0 = time.monotonic()
captured = io.StringIO()
with contextlib.redirect_stdout(captured):
    mod = types.ModuleType("c0_inputs_candidato")
    mod.__file__ = "contrastive_c0_inputs.py"
    exec(compile(src.decode(), "contrastive_c0_inputs.py", "exec"), mod.__dict__)
    jobs, PT = mod.jobs, mod.PT
    from wearusfm.training.run import load_index
    cfg = jobs.recipe("C0", 39237)
    history = jobs.read(jobs.old.HISTORICAL / "benchmark_C0.job.json")
    inputs = history["inputs"]
    pose_root = Path(cfg["loader"]["pose_root"])
    roots = [Path(p) for p in history["roots"]]
    before = {k: os.stat(item["path"]) for k, item in inputs.items()}
    index = load_index(Path(inputs["manifest"]["path"]), roots, cfg["datasets"], cfg["nested"])
print("byte stampati su stdout da import, ricetta e load_index (attesi 0):", len(captured.getvalue()))
print("insieme degli ingressi atteso:", set(inputs) == {"manifest", "window_seconds", "pose_stats", "scales"},
      "| pose_stats sotto pose_root:", Path(inputs["pose_stats"]["path"]) == pose_root / PT.STATS_FILE)
rows = [r for r, w in zip(index.rows, index.weights, strict=True) if w > 0]
poses = sum(PT.PoseStore.applies(r) for r in rows)
print("sessioni con peso positivo:", len(rows), "| di posa:", poses, "| array:", len(rows) + 2 * poses,
      "| il pacchetto pretende: 18972 17074 53120")
print("righe caricate dal manifest:", len(index.rows), "| con peso zero:", len(index.rows) - len(rows))
by = Counter(r["dataset"] for r in rows)
print("dataset:", len(by), dict(sorted(by.items())))

print()
print("=== A. CENSIMENTO DEGLI ULTIMI ACCESSI (solo stat, prima di ogni lettura di questo script)")
for k in sorted(inputs):
    st = before[k]
    print(f"ingresso {k:15s} {root_of(inputs[k]['path']):7s} ultimo accesso {full(st.st_atime)} | {st.st_size} byte")
folders = [index.path_of(r) for r in rows]
NAMES = ("metadata.json", "data_int16.npy", PT.POSE_FILE, PT.VALID_FILE)
def stat_row(i):
    row, folder = rows[i], folders[i]
    files = [("metadata.json", folder / "metadata.json"), ("data_int16.npy", folder / "data_int16.npy")]
    if PT.PoseStore.applies(row):
        target = PT.pose_dir(pose_root, folder)
        files += [(PT.POSE_FILE, target / PT.POSE_FILE), (PT.VALID_FILE, target / PT.VALID_FILE)]
    out = []
    for name, p in files:
        try:
            st = os.stat(p)
            out.append((row["dataset"], name, root_of(p), st.st_atime, st.st_size))
        except OSError as exc:
            out.append((row["dataset"], name, "ERR", None, type(exc).__name__))
    return out
tc = time.monotonic()
with ThreadPoolExecutor(max_workers=8) as pool:
    stats = [x for chunk in pool.map(stat_row, range(len(rows))) for x in chunk]
errs = [s for s in stats if s[2] == "ERR"]
print("file censiti:", len(stats), "| errori di stat:", len(errs), "| secondi del censimento:", round(time.monotonic() - tc, 1))
for e in errs[:10]:
    print("  ERR", e[0], e[1], e[4])
good = [s for s in stats if s[2] != "ERR"]
for root in ("WORK", "SCRATCH"):
    sel = [s for s in good if s[2] == root]
    print(f"{root}: file {len(sel)}, {sum(s[4] for s in sel) / 2**30:.2f} GiB")
for name in NAMES:
    sel = [s for s in good if s[1] == name and s[2] == "SCRATCH"]
    if sel:
        m = min(sel, key=lambda s: s[3])
        print(f"SCRATCH {name:20s} file {len(sel):6d} | accesso piu' vecchio {full(m[3])} ({m[0]}) | piu' 40 giorni: {full(m[3] + 40 * 86400)}")
print("SCRATCH, file per giorno dell'ultimo accesso (giorno: tipo numero):")
hist = defaultdict(Counter)
for ds, name, root, at, size in good:
    if root == "SCRATCH":
        hist[day(at)][name] += 1
for d in sorted(hist):
    print(f"  {d}: " + ", ".join(f"{k} {hist[d][k]}" for k in NAMES if hist[d][k]))
print("SCRATCH, per dataset (accesso piu' vecchio e piu' recente fra tutti i file del dataset):")
byds = defaultdict(list)
for ds, name, root, at, size in good:
    if root == "SCRATCH":
        byds[ds].append(at)
for ds in sorted(byds):
    print(f"  {ds:18s} file {len(byds[ds]):6d} | piu' vecchio {full(min(byds[ds]))} | piu' recente {full(max(byds[ds]))}")
work = [s for s in good if s[2] == "WORK"]
if work:
    print("WORK, per dataset:", dict(sorted(Counter(s[0] for s in work if s[1] == "data_int16.npy").items())))

print()
print("=== B. PROVA A CAMPIONE DELLA SCANSIONE DEL CANDIDATO")
checks = {k: jobs.identity(Path(item["path"])) for k, item in inputs.items()}
for k in sorted(inputs):
    print(f"ingresso {k}: {'uguale al pin' if checks[k]['sha256'] == inputs[k]['sha256'] else 'DIVERSO DAL PIN'} ({checks[k]['bytes']} byte)")
selected = mod._sample(rows)
chosen = [r for r in rows if mod._key(r) in selected]
print("sessioni nel campione del pacchetto:", len(chosen), "| secondi fin qui:", round(time.monotonic() - t0, 1))
ok = bad = 0
lat = []
for r in chosen:
    t = time.monotonic()
    try:
        folder, headers, probes = mod._inspect(index, r, pose_root, True)
        dt = time.monotonic() - t
        lat.append(dt)
        ok += 1
        desc = " ".join(f"{h['name']}:v{h['version'][0]}:{h['dtype']}:{'x'.join(map(str, h['shape']))}" for h in headers)
        print(f"OK  {r['dataset']:16s} {mod._key(r)[:10]} {root_of(folder):7s} {desc} | {dt * 1000:.0f} ms")
    except Exception as exc:
        bad += 1
        print(f"ERR {r['dataset']:16s} {mod._key(r)[:10]} {type(exc).__name__}: {clean(exc)[:400]}")
print(f"esito del campione: {ok} riuscite, {bad} fallite")
if lat:
    lat.sort()
    n = len(lat)
    print(f"tempo per sessione (sidecar, intestazioni e tre letture da 64 KiB per array): mediana {lat[n // 2] * 1000:.0f} ms, "
          f"massimo {lat[-1] * 1000:.0f} ms, somma {sum(lat):.1f} s")
print("secondi totali:", round(time.monotonic() - t0, 1))
PY
echo "uscita di python: $?"
echo "fine: $(date '+%H:%M:%S')"
