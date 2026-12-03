export const meta = {
  name: 'rilettura-bozza-review-release',
  description: 'Rilettura in sola lettura della bozza della review finale contro le fonti (cinque aree)',
  phases: [{ title: 'Rilettura', detail: 'un verificatore in sola lettura per area della bozza' }],
}

const BOZZA = '/Users/simonebenatti/dev/wearusfm/.claude/worktrees/claude-training-engine/docs/reviews/claude_review_contrastive_long_release_20261203.md'
const E = '/Users/simonebenatti/dev/wearusfm/.claude/worktrees/claude-training-engine/docs/reviews/claude_review_contrastive_long_release_20261203_evidence'
const C = '/private/tmp/claude-501/-Users-simonebenatti-dev-wearusfm/af7c0377-8fec-4211-a7d6-d075a9892443/scratchpad/rev_release/clone'

const SCHEMA = {
  type: 'object',
  properties: {
    area: { type: 'string' },
    affermazioni_controllate: { type: 'integer' },
    problemi: {
      type: 'array',
      items: {
        type: 'object',
        properties: {
          citazione: { type: 'string', description: 'frase della bozza, alla lettera' },
          problema: { type: 'string' },
          fonte: { type: 'string', description: 'file e riga che contraddice o non sostiene la frase' },
          correzione: { type: 'string' },
          gravita: { type: 'string', enum: ['errore_di_fatto', 'imprecisione', 'non_verificabile'] },
        },
        required: ['citazione', 'problema', 'fonte', 'correzione', 'gravita'],
      },
    },
    note: { type: 'string' },
  },
  required: ['area', 'affermazioni_controllate', 'problemi'],
}

const COMUNE = `Sei un verificatore in sola lettura. Usa SOLO lo strumento Read sui percorsi elencati sotto: niente web, niente comandi, nessuna modifica a nessun file.

Compito: rileggere una parte della bozza di una review tecnica e controllare OGNI affermazione di fatto (numeri, conteggi, nomi di file e di funzioni, citazioni, descrizioni di che cosa fa il codice, ordine degli eventi) contro le fonti indicate. Non giudicare lo stile e non giudicare il verdetto. Segnala solo cio' che una fonte contraddice o non sostiene. I conteggi vanno ricontati sulle uscite, riga per riga, non presi dai riassunti.

Per ogni problema: cita la frase della bozza alla lettera, scrivi che cosa dice la fonte (file e riga), proponi la correzione. Gravita': errore_di_fatto (la fonte dice altro), imprecisione (formulazione che la fonte non sostiene del tutto), non_verificabile (numero o fatto preciso che nelle fonti date non c'e'). Se una sezione non ha problemi non inventarne. Conta le affermazioni controllate. Rispondi in italiano.

Bozza da rileggere: ${BOZZA}
Cartella delle evidenze (E): ${E}
Copia in sola lettura del commit esaminato d58b12f0 (C): ${C}
`

const AREE = [
  {
    key: 'v1-verdetto-e-punto-1',
    prompt: `${COMUNE}
AREA 1. Controlla nella bozza: intestazione, sezione «Verdetto» (compresa la tabella dei quattro punti) e sezione «Punto 1 — Evidenze ammesse».

Fonti:
- ${C}/docs/prompt_claude_contrastive_long_release_20261203.md (il prompt di GPT: i quattro punti)
- ${C}/docs/contrastive_long_release_20261203.md (protocollo)
- ${E}/script_agenti/a1-evidenze/mut1.out.txt e ${E}/script_agenti/a1-evidenze/mut2.out.txt (riconta le righe che iniziano con «rifiutato» e quelle accettate)
- ${E}/rapporti/a1-evidenze.md
- ${E}/leonardo/letture_20261203.out.txt (impronte dei quattro ingressi piccoli)
- ${C}/results/infra/contrastive_targets_20261118/releases/benchmark_20261121/benchmark_CN.job.json (impronte fissate nel pacchetto)
- /private/tmp/claude-501/-Users-simonebenatti-dev-wearusfm/af7c0377-8fec-4211-a7d6-d075a9892443/scratchpad/rev_release/blocco_finale.txt (il blocco emesso da describe: deve comparire nella bozza identico e una sola volta)
- ${C}/results/infra/contrastive_targets_20261118/training_proposal_20261202/estimate.json (131 GPU-ore, 1.048,27 ore locali)

La frase attribuita a Simone nella bozza deve essere alla lettera questa, scritta da Simone il 03/12: «Il mio via copre già il checkout e i sei training previsti.»
Controlla in particolare: i conteggi «75 alterazioni rifiutate su 75», «38 rifiutate su 38», «37 rifiutate su 38»; le quattro percentuali di CN; «0,919%» e «0,604%»; i cinque file cambiati fra candidato e release; «45.663 byte».`,
  },
  {
    key: 'v2-punto-2',
    prompt: `${COMUNE}
AREA 2. Controlla nella bozza la sezione «Punto 2 — O-A, O-B, O-C, arresti e neutralità» (tutte e quattro le sottosezioni).

Fonti:
- ${E}/controlli/oa_mia.out.txt (riconta ACCETTATO e RIFIUTATO e che cosa rifiuta)
- ${E}/controlli/ob_mutazioni.out.txt
- ${E}/controlli/ob_premessa.out.txt
- ${E}/controlli/oc_ricevute_vere.out.txt
- ${E}/test/perimetro_nuovo.out.txt e ${E}/test/selezione_storica.out.txt
- ${E}/rapporti/a2-falsi-allarmi.md, ${E}/rapporti/a3-riduttore-ddp.md, ${E}/rapporti/a4-prefisso-e-politica.md
- ${E}/script_agenti/a4-prefisso-e-politica/run_all.out.txt (somma i «valori confrontati»)
- ${C}/src/wearusfm/training/ddp_layout.py (record_layout e verify_layout: dove avviene il confronto con le tracce storiche)
- ${C}/tests/cpu/test_contrastive_training_warmup.py (caso «blocked» a quattro processi) e ${C}/tests/cpu/test_contrastive_training_layout.py (test della doppia causa)
- ${C}/docs/contrastive_long_release_20261203.md (riga O-A, O-B, O-C e «Come leggere C0»)

Controlla in particolare: «6 accettazioni attese ... 14 rifiuti su 14»; l'elenco delle dodici cose rifiutate da O-A; «15 alterazioni rifiutate su 15»; i passi 129 e 257; «2.086»; «256 valori su 256» e «245 su 256»; «14 alterazioni rifiutate su 14 in ciascuna delle due esecuzioni»; «932»; «604 test superati su 604 (101 ... e 503 ...)»; la frase sul test a quattro processi con la ricevuta gia' presente sul rank 2.`,
  },
  {
    key: 'v3-punto-3-e-accortezze',
    prompt: `${COMUNE}
AREA 3. Controlla nella bozza la sezione «Sei accortezze per chi lancia» (C-1 ... C-6) e la sezione «Punto 3 — Costruttore, tempi, archivio». Qui conta soprattutto che le istruzioni operative siano VERE rispetto al codice: un'istruzione sbagliata farebbe perdere una cella.

Fonti:
- ${C}/scripts/release/contrastive_long_jobs.py (leggilo tutto: dependencies, submit_arguments, first_phase_pins, cell_files, preserve, execute, prepared_command)
- ${C}/scripts/release/contrastive_long_binding.py
- ${C}/scripts/slurm/contrastive_long_training.sbatch
- ${C}/docs/contrastive_long_release_20261203.md (sezione «Ordine operativo dopo la review»)
- ${E}/prova_a_secco/prova_costruttore.out.txt, ${E}/prova_a_secco/prova_binding2.out.txt, ${E}/prova_a_secco/ssh_finto.log.txt
- ${E}/controlli/controller_sim.out.txt
- ${E}/rapporti/a5-job-e-binding.md
- ${C}/results/infra/contrastive_targets_20261118/training_proposal_20261202/estimate.json
- ${E}/leonardo/letture2_20261203.out.txt (quota di WORK)

Domande precise a cui rispondere leggendo il codice:
a) C-1: con il prerequisito RUNNING o PENDING il costruttore rende davvero un comando con «--dopo»? Il percorso dello script passato a sbatch sta nel checkout?
b) C-2: in cell_files «release.json» viene scritto DOPO first_phase_pins? sacct ha davvero un tempo massimo di 30 secondi e un solo tentativo? Se sacct fallisce, il trainer non parte e preserve copia comunque il checkpoint a 5.000 nell'archivio 19618?
c) C-4: il controllo «--validate-only» non crea cartelle persistenti? Per una cella a 19.618 chiama first_phase_pins (archivio della fase 1 e sacct)?
d) Punto 3: ricontrolla tempi, «131,0», i conteggi «1 accettazione e 23 rifiuti», «2 accettazioni e 11 rifiuti», «2 accettazioni e 7 rifiuti utili» (in prova_binding2.out.txt un caso di «check» fallisce con «can't open file»: e' quello mal costruito), «14 file» d'archivio, «circa il 50%» di margine del limite del trainer sulla proiezione (calcola dai numeri di estimate.json: limite = requested_wall_s - 300; proiezione = projected_wall_s), «circa 3,9 GB» d'archivio (per braccio: due checkpoint da 463.190.144 byte piu' metriche per circa 15 KB a riga a 5.000 e a 19.618 righe).`,
  },
  {
    key: 'v4-leonardo-rischi-raccomandazioni',
    prompt: `${COMUNE}
AREA 4. Controlla nella bozza le sezioni «Due rischi che restano», «Raccomandazioni» e «Letture su Leonardo».

Fonti:
- ${E}/leonardo/letture_20261203.out.txt, ${E}/leonardo/letture2_20261203.out.txt, ${E}/leonardo/letture3_20261203.out.txt, ${E}/leonardo/letture4_20261203.out.txt
- ${C}/results/infra/contrastive_targets_20261118/training_proposal_20261202/estimate.json (update_s, proiezioni: quanti minuti servono per 576 passi e per 5.000 passi; GPU-ore attese e richieste per una fase a 5.000)
- ${C}/scripts/release/contrastive_long_readout.py (il comando di lettura anticipata usa R.read, R.PROPOSAL, R.BENCHMARK, R.Path, R.prefix_gradients: esistono con questi nomi? prefix_gradients ha tre argomenti in quell'ordine? i messaggi d'errore hanno la forma citata nella bozza?)
- ${C}/src/wearusfm/training/ddp_layout.py e ${C}/scripts/release/contrastive_long_jobs.py (che cosa succede se la lettura dei gruppi fallisce; quali file archivia preserve)
- ${E}/controlli/controller_sim.out.txt (riga «restano solo su SCRATCH»)
- ${E}/rapporti/a2-falsi-allarmi.md, ${E}/rapporti/a3-riduttore-ddp.md, ${E}/rapporti/a6-regole-di-lettura.md
- ${C}/docs/contrastive_long_release_20261203.md (paragrafo «Rinfresco SCRATCH del 03/12»)

Controlla in particolare: nome e porta del servizio di accounting; le reti 10.0.248.x e 10.128.x; «281 nostri job»; «24 ore»; «1.354.182 ... su 2.000.000»; «30,97 GiB» liberi (dalle due cifre in KB di letture2: quota meno usato, diviso 1.048.576); «circa un'ora e cinquanta»; «da 7,1 a 11,7 GPU-ore»; «circa un quarto d'ora»; i quattro file che restano solo su SCRATCH; la data «12/11» e «22/12» (12/11 piu' 40 giorni).`,
  },
  {
    key: 'v5-non-verificato-gpt-metodo',
    prompt: `${COMUNE}
AREA 5. Controlla nella bozza le sezioni «Che cosa non è verificato», «Rilievi non bloccanti per GPT», «Come ho lavorato», «Evidenze» e «Prompt per GPT». Controlla anche la coerenza interna: il prompt per GPT non deve affermare nulla che il resto della bozza non dica, e nessun numero deve comparire con due valori diversi in punti diversi della bozza.

Fonti:
- ${E}/rapporti/a1-evidenze.md, a2-falsi-allarmi.md, a3-riduttore-ddp.md, a4-prefisso-e-politica.md, a5-job-e-binding.md, a6-regole-di-lettura.md (tutti in ${E}/rapporti/)
- ${C}/docs/decisioni.md (leggi le righe 8430-8445: voce del 03/12 con D-1, D-2, D-3)
- ${C}/docs/contrastive_long_release_20261203.md
- ${C}/tests/cpu/test_contrastive_training_warmup.py (righe 100-125 e 165-180: il caso «blocked»)
- ${E}/script_agenti/a1-evidenze/mut1.out.txt e mut2.out.txt (i conteggi 38 e 37 contro i 37 e 36 scritti nel rapporto a1)
- elenco reale dei file: la cartella ${E} contiene le sottocartelle test, controlli, prova_a_secco, leonardo, rapporti, script_agenti (la sottocartella verifica_bozza verra' aggiunta dopo questa rilettura: non segnalarla).

Controlla in particolare: che ogni voce di «Che cosa non è verificato» sia davvero dichiarata non verificata nei rapporti o non contraddetta da essi; che la frase su D-2 riporti il testo firmato («Adottare la ripresa con backward preparatorio per i tre bracci») e che decisioni.md metta davvero i tre confronti dentro D-2; che «I loro rilievi non bloccanti coincidono con le accortezze C-1, C-2 e C-3» sia sostenuto dai rapporti a5 e a6; che il protocollo contenga alla lettera «I bracci possono avanzare indipendentemente»; che le cinque note del prompt per GPT corrispondano ai rilievi G-1 ... G-5 e alle accortezze.`,
  },
]

phase('Rilettura')
const risultati = await parallel(AREE.map(a => () =>
  agent(a.prompt, { label: a.key, phase: 'Rilettura', schema: SCHEMA, agentType: 'fact-checker', model: 'opus' })
    .then(r => ({ key: a.key, ...r }))))
const validi = risultati.filter(Boolean)
log(`${validi.length} verificatori su ${AREE.length} hanno risposto`)
return {
  risposte: validi,
  mancanti: AREE.length - validi.length,
  totale_affermazioni: validi.reduce((s, r) => s + (r.affermazioni_controllate || 0), 0),
  totale_problemi: validi.reduce((s, r) => s + (r.problemi ? r.problemi.length : 0), 0),
}
