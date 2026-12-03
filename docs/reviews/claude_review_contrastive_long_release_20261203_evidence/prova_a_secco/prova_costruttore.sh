#!/bin/bash
# Prova a secco del costruttore dei comandi fino al submitter.
# HOME finta: il registro dei job e' una cartella temporanea; ssh e' uno script finto che non contatta nessuno.
set -uo pipefail
D="$1"; CL="$D/clone"; DEPLOY=$(cat "$D/deploy.sha")
FH="$D/home_finta"; rm -rf "$FH"; mkdir -p "$FH/wearusfm_local/jobs"
ln -s /Users/simonebenatti/Documents "$FH/Documents"; ln -s /Users/simonebenatti/.venvs "$FH/.venvs"
REG="$FH/wearusfm_local/jobs"
cat > "$D/ssh_finto.sh" <<'EOS'
#!/bin/bash
# ssh finto: registra argomenti e stdin, risponde con un ID di job inventato. Non apre connessioni.
N=$(cat "$CONTATORE" 2>/dev/null || echo 990000); N=$((N+1)); echo "$N" > "$CONTATORE"
{ echo "=== chiamata $N"; printf 'ARG: %s\n' "$@"; echo "--- stdin (prime righe e conteggio)"; cat > "$STDIN_TMP"; head -3 "$STDIN_TMP"; wc -l < "$STDIN_TMP"; } >> "$LOG_SSH"
echo "$N"
EOS
chmod +x "$D/ssh_finto.sh"
export CONTATORE="$D/contatore.txt" LOG_SSH="$D/ssh_finto.log" STDIN_TMP="$D/stdin.tmp"; rm -f "$CONTATORE" "$LOG_SSH"
cd "$CL"
render() { HOME="$FH" python3 scripts/release/contrastive_long_jobs.py command "$@" --sha "$DEPLOY"; }
invia() {  # esegue il comando reso, con registro temporaneo e ssh finto inseriti prima degli argomenti di sbatch
  local json="$1"
  python3 - "$json" "$REG" "$D/ssh_finto.sh" <<'EOP'
import json, shlex, subprocess, sys, os
r = json.loads(sys.argv[1]); reg, ssh = sys.argv[2], sys.argv[3]
argv = shlex.split(r["cmd"])
assert argv[0].endswith(".venvs/wearusfm-tok/bin/python") and argv[1].endswith("wearusfm-gpt-science/scripts/submit_job.py"), argv[:2]
argv = argv[:2] + ["--registro", reg, "--ssh", ssh] + argv[2:]
env = dict(os.environ)
out = subprocess.run(argv, cwd=r["workdir"], capture_output=True, text=True, env=env)
print("   submitter ->", out.returncode, out.stdout.strip(), out.stderr.strip()[-300:])
EOP
}
echo "### 1. checkout"; J=$(render checkout) || { echo "render fallito"; exit 1; }; echo "$J" | python3 -c "import json,sys; r=json.load(sys.stdin); print('workdir:', r['workdir']); print('cmd:', r['cmd'])"; invia "$J"
echo "### 1b. checkout una seconda volta (ID gia' usato: deve rifiutare)"; render checkout 2>&1 | tail -1
echo "### 2. C0-5000 senza estratto sacct (deve rifiutare)"; render C0-5000 2>&1 | tail -1
CK=$(python3 -c "import json;print(json.load(open('$REG/CONTRAST-LONG-checkout-20261203/state.json'))['job_slurm'])")
echo "$CK|CONTRAST-LONG-checkout-20261203|COMPLETED|0:0" > "$D/sacct_checkout.txt"
echo "### 3. C0-5000, CN-5000, CR-5000 con checkout COMPLETED"
for c in C0-5000 CN-5000 CR-5000; do J=$(render $c --prerequisite-sacct "$D/sacct_checkout.txt") || { echo "render $c fallito"; continue; }; echo "$J" | python3 -c "import json,sys; r=json.load(sys.stdin); print('cmd:', r['cmd'])"; invia "$J"; done
echo "### 4. casi di rifiuto del prerequisito"
echo "$CK|CONTRAST-LONG-checkout-20261203|FAILED|1:0" > "$D/sacct_bad.txt"; echo -n "FAILED: "; render C0-19618 --prerequisite-sacct "$D/sacct_bad.txt" 2>&1 | tail -1
P=$(python3 -c "import json;print(json.load(open('$REG/CONTRAST-LONG-C0-5000-20261203/state.json'))['job_slurm'])")
echo "$CK|CONTRAST-LONG-C0-5000-20261203|COMPLETED|0:0" > "$D/sacct_bad.txt"; echo -n "ID SLURM di un altro job: "; render C0-19618 --prerequisite-sacct "$D/sacct_bad.txt" 2>&1 | tail -1
echo "$P|CONTRAST-LONG-C0-5000-20261203|COMPLETED|0:0" > "$D/sacct_old.txt"; touch -t 202612031700 "$D/sacct_old.txt"; echo -n "estratto vecchio: "; render C0-19618 --prerequisite-sacct "$D/sacct_old.txt" 2>&1 | tail -1
echo "$P|CONTRAST-LONG-C0-5000-20261203|RUNNING|0:0" > "$D/sacct_run.txt"; echo "RUNNING (resa con dipendenza, NON inviata):"; render C0-19618 --prerequisite-sacct "$D/sacct_run.txt" 2>&1 | python3 -c "import json,sys; t=sys.stdin.read(); 
try: print('   cmd:', json.loads(t)['cmd'])
except Exception: print('  ', t.strip()[-200:])"
echo "### 5. le tre continuazioni con la propria fase a 5.000 COMPLETED"
for a in C0 CN CR; do P=$(python3 -c "import json;print(json.load(open('$REG/CONTRAST-LONG-$a-5000-20261203/state.json'))['job_slurm'])"); echo "$P|CONTRAST-LONG-$a-5000-20261203|COMPLETED|0:0" > "$D/sacct_$a.txt"; J=$(render $a-19618 --prerequisite-sacct "$D/sacct_$a.txt") || { echo "render fallito"; continue; }; echo "$J" | python3 -c "import json,sys; r=json.load(sys.stdin); print('cmd:', r['cmd'])"; invia "$J"; done
echo "### 6. SHA di deploy diverso da quello legato (deve rifiutare)"; HOME="$FH" python3 scripts/release/contrastive_long_jobs.py command checkout --sha d58b12f0aca827ef9e3bf1f0a1f9372e27ccb545 2>&1 | tail -1
echo "### registro temporaneo"; HOME="$FH" /Users/simonebenatti/.venvs/wearusfm-tok/bin/python scripts/submit_job.py --registro "$REG" --stato 2>&1 | head -12
echo "### somma delle GPU-ore dichiarate al submitter"; python3 - "$REG" <<'EOP'
import json, sys, pathlib
tot = 0
for p in sorted(pathlib.Path(sys.argv[1]).glob("*/state.json")):
    s = json.loads(p.read_text()); tot += s["gpu_ore_stimate"]; print(f"   {s['id']:38s} {s['stato']:11s} gpu_ore={s['gpu_ore_stimate']:.4f} sha={s['codice_sha'][:8]} dopo={s.get('dopo')}")
print("   totale GPU-ore dichiarate:", round(tot, 6))
EOP
echo "### stato del clone di prova"; git status --porcelain | head -3; echo "(fine)"
