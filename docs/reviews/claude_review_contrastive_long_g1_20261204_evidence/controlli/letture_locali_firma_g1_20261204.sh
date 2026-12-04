#!/bin/bash
# Sul Mac, dalla radice del worktree, dopo `git fetch origin`. Sola lettura del repository.
# Uso: bash <questo file> > letture_locali_firma_g1_20261204.out.txt
G1=e8463320fb1cd73626be139eca7d9fab8a5945f9    # G-1 come l'ho rivista
INT=214a11bd38e04bd1c9a56e28d00471fe78f93859   # integrazione di GPT dopo la review
FIR=683c3789bfd2e78db77fd81e565806d79ef8419d   # registrazione della firma di Simone
DEP=08f9281177517a81c6564e59b2cdb7667507ebe6   # commit consegnato su Leonardo (binding)
echo "lettura del $(date '+%d/%m/%Y %H:%M:%S')"
echo "== punte su origin"
git ls-remote origin refs/heads/codex/contrastive-target-windows-20261118 refs/heads/claude/scaling-49046-ops-20261123 refs/heads/worktree-claude-training-engine
echo "== commit di GPT dopo la G-1 rivista: SHA, ora del committer, ora dell'autore, titolo"
git log --format='%H committer %cI autore %aI %s' "$G1..$FIR"
echo "== file cambiati da GPT fra la G-1 rivista e la registrazione della firma"
git diff --stat "$G1" "$FIR"
echo "== il commit della firma cambia la sezione G-1 del protocollo rispetto all'integrazione? righe aggiunte o tolte nel protocollo fra $INT e $FIR"
git diff -U0 "$INT" "$FIR" -- docs/contrastive_long_release_20261203.md | grep -E '^[+-]' | grep -v -E '^(\+\+\+|---)' | cut -c1-400
echo "(fine confronto)"
echo "== decisioni.md alla punta di GPT: la firma, parole di Simone riportate da GPT"
git show "${FIR}:docs/decisioni.md" | grep -n -E 'Sì, firmo G-1' | cut -c1-400
echo "== protocollo alla punta di GPT: titoli in grassetto della sezione G-1"
git show "${FIR}:docs/contrastive_long_release_20261203.md" | grep -n -o -E '^\*\*[^*]+\*\*'
echo "== protocollo alla punta di GPT: frasi che rispondono alle richieste della review"
git show "${FIR}:docs/contrastive_long_release_20261203.md" | grep -n -o -E 'Qualunque altro esito finale ferma il braccio a quella dose|La cella resta esclusa anche dopo la review|Il checkpoint originale resta escluso|Prima di \*qualsiasi\* estrazione a valle[^.]*\.|È ammissibile un solo checkpoint per braccio e dose|una nuova release GPT rivista da Claude prima del deploy|convergenza di tutti i 280 fit previsti|Un arresto anticipato è decisione di Simone|senza `--dopo`, e invia da sola la prima continuazione ammessa|sul codice comune di lettura|entro tre errori standard Monte Carlo'
echo "== comparatore consegnato: regola Monte Carlo e intervallo delle misure descrittive"
git show "${DEP}:scripts/contrastive_compare.py" | grep -n -E '^MC_BOUNDARY_SE|monte_carlo_boundary_rule|"ci95": np.quantile\(100'
