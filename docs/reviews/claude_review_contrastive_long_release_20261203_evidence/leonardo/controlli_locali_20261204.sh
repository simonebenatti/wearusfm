#!/bin/bash
# Sul Mac, dalla radice del worktree, DOPO l'invio della sonda e PRIMA di toccare registro e decisioni. Sola lettura.
# Uso: bash <questo file> > controlli_locali_20261204.out.txt
# Subito prima dell'invio (fra il commit delle 15:53:02 e la lettura della coda delle 15:53:24) avevo letto a mano:
# git ls-remote e git rev-parse HEAD = 9cd11feb83c90595790421a9a296db568613769d, git status --short senza righe.
# Quelle tre letture non sono state salvate in un file. Questo controllo, fatto dopo, mostra che il commit e' la punta
# pubblicata del ramo e che nessun file tracciato e' cambiato rispetto a quel commit.
E=docs/reviews/claude_review_contrastive_long_release_20261203_evidence
echo "controlli locali del $(date '+%d/%m/%Y %H:%M:%S')"
echo "== impronta, righe e byte della copia del log nel repository (sul cluster: letture11, ultime due righe)"
shasum -a 256 "$E/leonardo/SONDA-SACCT-NODO-20261203_66191620.out.txt" | cut -d' ' -f1
echo "righe: $(wc -l < "$E/leonardo/SONDA-SACCT-NODO-20261203_66191620.out.txt" | tr -d ' '); byte: $(wc -c < "$E/leonardo/SONDA-SACCT-NODO-20261203_66191620.out.txt" | tr -d ' ')"
echo "== impronta dello script della sonda nel worktree"
shasum -a 256 "$E/leonardo/sonda_sacct_nodo_job.sbatch" | cut -d' ' -f1
echo "== commit da cui e' partito l'invio: SHA, data del commit, titolo"
git log -1 --format='%H %cI %s' 9cd11feb83c90595790421a9a296db568613769d
echo "== punta locale, poi punta su origin del ramo worktree-claude-training-engine"
git rev-parse HEAD
git ls-remote origin refs/heads/worktree-claude-training-engine
echo "== file tracciati modificati rispetto a quel commit: righe di git diff --stat HEAD (atteso 0)"
git diff --stat HEAD | wc -l | tr -d ' '
echo "== file non tracciati (attesi: solo le prove create dopo l'invio)"
git status --short
