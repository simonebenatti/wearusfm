export const meta = {
  name: 'factcheck-review-finish-49046',
  description: 'Rilettura contro le fonti della bozza della review delle cinque continuazioni a 49.046 (agenti in sola lettura)',
  phases: [{ title: 'Rilettura contro le fonti', detail: 'quattro lettori in sola lettura, uno per gruppo di sezioni' }],
}

const W = '/Users/simonebenatti/dev/wearusfm/.claude/worktrees/claude-training-engine'
const REVIEW = W + '/docs/reviews/claude_review_contrastive_finish_49046_20261229.md'
const E = W + '/docs/reviews/claude_review_contrastive_finish_49046_20261229_evidence'
const C = '/private/tmp/claude-501/-Users-simonebenatti-dev-wearusfm/af7c0377-8fec-4211-a7d6-d075a9892443/scratchpad/rev_finish/clone'

const FILES = {
  l12: E + '/leonardo/letture12_genitori_percorsi_coda_20261229.out.txt',
  l13: E + '/leonardo/letture13_reservation_e_genitori_decay_20261229.out.txt',
  l14: E + '/leonardo/letture14_verifica_archivio_recupero_20261229.out.txt',
  l14s: E + '/leonardo/letture14_verifica_archivio_recupero_20261229.sh',
  l15: E + '/leonardo/letture15_genitori_cn_cr_margini_tempi_20261229.out.txt',
  l16: E + '/leonardo/letture16_stato_prima_del_verdetto_20261229.out.txt',
  l17: E + '/leonardo/letture17_verified_parent_cn_cr_20261229.out.txt',
  l17s: E + '/leonardo/letture17_verified_parent_cn_cr_20261229.sh',
  l18: E + '/leonardo/letture18_stato_alla_stesura_20261229.out.txt',
  conti: E + '/conti/conti_tempi_spazio_20261229.txt',
  matrix: E + '/comandi/uscite/04_matrix.json',
  c00: E + '/comandi/uscite/00_intestazione.txt',
  c02: E + '/comandi/uscite/02_bash_n.txt',
  c03: E + '/comandi/uscite/03_pytest.txt',
  c04e: E + '/comandi/uscite/04_matrix.err.txt',
  c05: E + '/comandi/uscite/05_describe.txt',
  c05e: E + '/comandi/uscite/05_describe.err.txt',
  c06: E + '/comandi/uscite/06_controlli_aggiuntivi.txt',
  ledger: E + '/ledger/estratto_ledger_contrast_20261229.txt',
  diff: E + '/diff/file_cambiati_4ef65e40_79077c9f.txt',
  wf: E + '/workflow/risultato_wf_c55b7581-49b.json',
  storage: C + '/docs/contrastive_finish_storage_20261229.md',
  piano: C + '/docs/contrastive_finish_49046_20261229.md',
  decisioni: C + '/docs/decisioni.md',
  f49: C + '/scripts/release/finish_49046.py',
  fsub: C + '/scripts/release/finish_submit.py',
  frev: C + '/scripts/release/finish_review.py',
  ext: C + '/scripts/release/contrastive_extension_jobs.py',
  longjobs: C + '/scripts/release/contrastive_long_jobs.py',
  submit: C + '/scripts/submit_job.py',
  monitor: C + '/scripts/release/contrastive_c0_monitor.py',
  sbatch: C + '/scripts/slurm/finish_49046.sbatch',
}

const COMUNE = `Sei un lettore in sola lettura. Devi confrontare con le fonti una parte di una bozza di review scritta in italiano.
Usa SOLO lo strumento Read sui file indicati (percorsi assoluti). Non usare la rete. Non eseguire comandi. Non modificare nulla.

La bozza e': ${REVIEW}
Leggila tutta una volta per avere il contesto, poi controlla SOLO la parte che ti e' assegnata.

Per ogni affermazione verificabile della tua parte (numero, data, ora, nome di file o di funzione, numeri di riga, citazione fra «», stato di un job, impronta, conteggio, risultato di un controllo) apri la fonte indicata e controlla che dica proprio quello.
Segnala SOLO le discrepanze:
- "errore": la fonte dice una cosa diversa (numero, nome, riga, esito sbagliati) oppure la citazione fra «» non e' letterale;
- "non_sostenuto": l'affermazione non si trova nella fonte citata ne' nelle altre fonti che ti ho dato;
- "imprecisione": la fonte dice la stessa cosa ma la bozza la rende in modo che puo' ingannare (arrotondamento sbagliato, sezione o file citato sbagliato, riga spostata di piu' di 3 righe).
Non segnalare questioni di stile, opinioni, o cose che non puoi controllare con i file dati: per queste ultime aggiungi una voce in "non_controllabili".
Le impronte abbreviate con i puntini (per esempio 8cf9618f…) si controllano sui primi caratteri.
I numeri italiani usano il punto per le migliaia e la virgola per i decimali: 66.918.376 kB e' 66918376; 0,231 e' 0.231.
Conta quante affermazioni hai controllato davvero.`

const SCHEMA = {
  type: 'object',
  properties: {
    affermazioni_controllate: { type: 'integer' },
    discrepanze: {
      type: 'array',
      items: {
        type: 'object',
        properties: {
          tipo: { type: 'string', enum: ['errore', 'non_sostenuto', 'imprecisione'] },
          dove_nella_bozza: { type: 'string', description: 'sezione e citazione breve del testo della bozza' },
          fonte: { type: 'string', description: 'file e punto della fonte' },
          cosa_dice_la_fonte: { type: 'string' },
          correzione_proposta: { type: 'string' },
        },
        required: ['tipo', 'dove_nella_bozza', 'fonte', 'cosa_dice_la_fonte', 'correzione_proposta'],
      },
    },
    non_controllabili: { type: 'array', items: { type: 'string' } },
  },
  required: ['affermazioni_controllate', 'discrepanze', 'non_controllabili'],
}

const PARTI = [
  {
    key: 'testa-e-sezione-1',
    prompt: `${COMUNE}

LA TUA PARTE: dall'inizio della bozza fino alla fine della sezione «1. Che cosa puo' fermare il lancio» (intestazione, «Verdetto», 1.1, 1.2, 1.3).

Fonti:
- Letture della quota e della coda su Leonardo: ${FILES.l12} (sezione 6 e sezione 2), ${FILES.l16}, ${FILES.l18}. La quota e' la riga con due numeri grandi: il primo sono i kB usati, il secondo la quota in kB. Liberi = quota meno usati.
- Conti del revisore: ${FILES.conti} (sezioni 1-5).
- Matrice delle celle (limiti e scadenze): ${FILES.matrix}.
- Documento di GPT su coda e spazio: ${FILES.storage} (le citazioni fra «» della sezione 1.1 vengono da qui, riga 40 circa; la tabella delle ore limite e' alle righe 16-22).
- Mandato registrato da GPT: ${FILES.decisioni}, voce «29/12/2026 · Linea 3 · Cinque continuazioni residue» (leggi dalla riga 8485 alla 8505 con offset e limit).
- Prenotazione s_res_cmcc: ${FILES.l13} (sezione A).
- Attese in coda: ${FILES.l15} (sezione B, ultima colonna = ora di invio) e ${FILES.l18} (riga di DELTA 513183).
- Conteggi della review a piu' agenti: ${FILES.wf} (JSON: sotto "dimensioni" ogni elemento ha "lettura.rilievi" con campo "gravita" MINORE o NOTA e "verifica.verdetti"; sotto "critico.buchi" i buchi). Il file e' grande: leggilo a pezzi se serve. La bozza dice: 6 lettori, 5 verificatori, 1 critico; 0 bloccanti; 12 rilievi minori di cui 8 distinti; 20 note; 7 buchi.
- Piano di GPT (per «86,45 attese» e «151»): ${FILES.piano}.

Controlla in particolare: ogni cella delle due tabelle; i conti 12.984 kB, 3.281 s, 13,9 MB all'ora, 0,326 GiB al giorno, 16 ore; 7,48 e 7,476; 57,48 e 6,33; le cinque ore limite; le tre date della tabella 1.2; «piu' di 31 ore»; la citazione del mandato, parola per parola.`,
  },
  {
    key: 'sezione-2-righe-1a-4',
    prompt: `${COMUNE}

LA TUA PARTE: nella sezione «2. I nove punti chiesti da GPT», il capoverso iniziale e le righe 1a, 1b, 2, 3 e 4 della tabella.

Fonti:
- ${FILES.l12} (sezioni 1, 4, 5, 5b, 5c): impronte dei genitori e del recupero, contabilita'.
- ${FILES.c05}: il blocco con i parent_pins (sei pin per braccio, tre bracci): servono per «18 pin su 18 uguali ai file su WORK»: confronta tu i 18 valori del blocco con le impronte di ${FILES.l12} sezione 4.
- ${FILES.l13} (sezione B): validate_parent del trainer.
- ${FILES.l14} e il suo script ${FILES.l14s}: le tre verifiche sull'archivio del recupero.
- ${FILES.l17} e il suo script ${FILES.l17s}: verified_parent sui file veri e campi dell'archivio del recupero.
- ${FILES.l15} (sezione A): contabilita' dei tre job a 5.000.
- ${FILES.c06} (sezioni 1, 2, 6): identita' del trainer, numero di file diversi, ricevuta.
- Codice del candidato: ${FILES.f49}, ${FILES.fsub}, ${FILES.frev}. Controlla che le righe citate (per esempio «finish_49046.py 71-78», «finish_submit.py 115-128», «finish_49046.py 218-225», «finish_review.py 92-105») contengano davvero quello che la bozza dice.

Controlla in particolare: «0 righe di differenza»; «su src/ e su altri 16 percorsi»; «24 file diversi in tutto, nessuno sotto src/»; «dieci file richiesti» (conta l'insieme required in verify_completed per il caso del recupero, righe 151-152 di finish_49046.py); che check_lead chieda davvero tutte le cose elencate nella riga 3; che il filtro si applichi in tre punti (sul Mac in validate_login, sul nodo in lead_proof, alla verifica dell'archivio in verify_completed); l'impronta 4df15fd3; l'impronta 3227df87.`,
  },
  {
    key: 'sezione-2-righe-5-9-e-riscontri',
    prompt: `${COMUNE}

LA TUA PARTE: nella sezione «2. I nove punti chiesti da GPT», le righe 5, 6, 7, 8 e 9 della tabella e tutto l'elenco «Altri riscontri sui file veri, utili per la tranche» fino alla fine della sezione 2.

Fonti:
- ${FILES.conti} (sezioni 1, 2, 6).
- ${FILES.c06} (sezioni 7, 8, 9).
- ${FILES.ledger}.
- ${FILES.l12} (sezioni 3, 3b, 7), ${FILES.l18}.
- ${FILES.l15}: sezione F (orari dei file del recupero), sezione H (timeout), sezioni I (tre blocchi: CN, CR, C0) e L (recupero). Qui stanno i margini di copertura, i contatori d'allarme, le righe superate da _check_update, i tempi per aggiornamento (media, p50, massimi).
- ${FILES.l14} e ${FILES.l17}: tempi di CPU.
- ${FILES.c00}, ${FILES.c02}, ${FILES.c03}, ${FILES.c04e}, ${FILES.c05e}: i cinque comandi rieseguiti.
- Codice del candidato: ${FILES.fsub} (righe 37-41 e 61-65), ${FILES.f49} (righe 262-263), ${FILES.frev} (righe 77-89).
- ${FILES.matrix}.
Le affermazioni sull'«Interblocco con lo storage» (commit 6e8d8a24 e 9d4fad34) non si possono controllare con questi file: mettile in non_controllabili.

Controlla in particolare: 135.900 s e 151 GPU-ore; 1.208,266667; 636.724 = 2.000.000 - 1.363.276; le soglie 32 / 0,8 / 0,9 / 0,9; «38 blocchi su 38», 310 query, 0,9884 / 0,9951 / 0,9961; «18 blocchi su 18», 344 query; contatori (0, 0) in quattro checkpoint; «19.618 righe su 19.618» per CN, CR e C0; 0,990 / 1,058 / 1,108; mediane 0,961-0,972; 1,93-1,99; 21 s fra 00:58:05 e 00:58:26; 300 s; 7,4 s e 11,7 s; KillWait e OverTimeLimit; 388 test in 85,86 s; che il ledger non cambi (impronta uguale prima e dopo).`,
  },
  {
    key: 'sezioni-3-6',
    prompt: `${COMUNE}

LA TUA PARTE: le sezioni «3. Rilievi minori» (gli otto rilievi numerati e le note), «4. Se un job non chiude da solo», «5. Limiti di questa review» e «6. Evidenze».

Fonti:
- Codice del candidato: ${FILES.f49} (per intero), ${FILES.fsub} (per intero), ${FILES.ext} (funzione prerequisites alle righe 105-143: e' la vecchia via del 16/12; funzione check_accounting alle righe 163-169), ${FILES.longjobs} (funzione archive_phase, righe 240-284 circa), ${FILES.submit} (funzione classify e le transizioni di stato: cerca "rifiutato" e "dopo-rifiuto"), ${FILES.monitor} (progress.json scritto da thread), ${FILES.sbatch}.
- ${FILES.c06} (sezioni 7 e 9), ${FILES.l12} (sezione 3b: riferimenti di deploy), ${FILES.l15} (sezioni B, F, H, I), ${FILES.piano} (per cio' che il piano dice o non dice: first-update, conservare i file diagnostici, guasti comuni).
- ${FILES.wf}: i rilievi dei lettori (per controllare che gli otto rilievi della bozza corrispondano a rilievi MINORE dei lettori e che la bozza non ne cambi il senso).

Controlla in particolare:
- rilievo 3: conta le chiamate a sacct sul nodo per cella seguendo execute -> recovery_gate, verified_parent (base.verified_parent fa check_accounting per 5.000 e 19.618 e ritorna a 19.618; per le celle a 49.046 si aggiunge verify_completed), lead_proof. La bozza dice 3 / 4 / 5 piu' una di scontrol, e che la prima lettura di contabilita' e scontrol avvengono prima di control.mkdir.
- rilievo 5: i 27 s (in ${FILES.l15}: avvio del job 474339 alle 19:16:36, allocation.json alle 19:17:03).
- rilievo 7: i due messaggi (FileNotFoundError su allocation.json; «wrong first decay update»).
- nota sui tempi: +7% e +12%, 67 s, 10 minuti, 2,325 s e 315 s (questi ultimi due stanno in ${FILES.piano} o nella nota di GPT: se non li trovi, mettili in non_controllabili).
- nota «circa 16 MB a cella»: somma in ${FILES.l15} sezione F i file fixed_eval.jsonl, fixed_eval_set.json, origin_sessions.json, pose_panel.jsonl, pose_panel_set.json, pose_provenance.json, progress.jsonl e i due log.
- sezione 4: che il controller in caso di TIMEOUT, NODE_FAIL o CANCELLED non scriva ricevuta ne' archivio (archive_phase gira solo se il processo Python arriva a chiamarla).
- sezione 6: i nomi dei file elencati. I file che esistono nella cartella delle evidenze sono: comandi/esegui_controlli_documento_79077c9f.sh; comandi/controlli_aggiuntivi_candidato_20261229.sh; comandi/uscite/00_intestazione.txt, 02_bash_n.txt, 03_pytest.txt, 04_matrix.json, 04_matrix.err.txt, 05_describe.txt, 05_describe.err.txt, 06_controlli_aggiuntivi.txt; conti/conti_tempi_spazio_20261229.py e .txt; diff/file_cambiati_4ef65e40_79077c9f.txt; ledger/estratto_ledger_contrast_20261229.txt; leonardo/letture12...18 (sette letture: 12, 13, 14, 15, 16, 17, 18, ognuna con .sh e .out.txt); workflow/risultato_wf_c55b7581-49b.json, workflow/script_del_workflow.js, workflow/fatti_verificati_dati_ai_lettori.md. Segnala se la bozza cita un file che non e' in questo elenco.`,
  },
]

phase('Rilettura contro le fonti')
const esiti = await parallel(PARTI.map(p => () =>
  agent(p.prompt, { label: 'rilettura:' + p.key, phase: 'Rilettura contro le fonti', schema: SCHEMA, agentType: 'fact-checker', model: 'opus' })
    .then(r => ({ parte: p.key, esito: r }), e => ({ parte: p.key, errore: String(e && e.message || e) }))))
const tutte = esiti.filter(Boolean)
log('parti rilette: ' + tutte.filter(t => t.esito).length + ' su ' + PARTI.length)
return tutte
