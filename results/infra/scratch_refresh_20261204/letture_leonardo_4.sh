#!/bin/bash
# Quarta lettura di SOLA LETTURA su Leonardo (04/12/2026): la pulizia automatica di $SCRATCH e' davvero applicata? Quanto spazio c'e'
# nelle aree permanenti? Solo operazioni leggere: nessun passaggio con stat su data/raw o data/processed. Non scrive nulla sul cluster.
# Uso dal Mac:  ssh -o BatchMode=yes leonardo bash -s < letture_leonardo_4.sh > uscita.txt
set -u
S=/leonardo_scratch/large/userexternal/sbenatti
W=/leonardo_work/IscrB_WearUsFM
F=/leonardo_scratch/fast/IscrB_WearUsFM
NOW=$(date +%s)
echo "# Letture su Leonardo (sola lettura), $(date '+%Y-%m-%d %H:%M:%S %Z'), nodo $(hostname -s)"

echo "## 1) registri della pulizia automatica in \$HOME (la guida CINECA: un file CLEAN_<aaaammgg>.log per ogni giorno con cancellazioni)"
n=$(ls -1 "$HOME" 2>/dev/null | grep -c '^CLEAN_')
echo "file CLEAN_* in \$HOME: $n"
ls -1 "$HOME" 2>/dev/null | grep '^CLEAN_' | sort | sed -n '1,3p;$p'
for f in $(ls -1 "$HOME" 2>/dev/null | grep '^CLEAN_' | sort | tail -n 5); do
  echo "$f|righe=$(wc -l < "$HOME/$f")|righe_sotto_il_perimetro_del_progetto=$(grep -c -E "$S/(data|wearusfm_runs|external)/" "$HOME/$f")|byte=$(stat -c %s "$HOME/$f")"
done

echo "## 2) quote (unita' binarie): WORK e FAST del progetto, SCRATCH dell'utente"
lfs quota -hp 20147512 "$W" 2>&1 | sed -n '1,6p'
echo "-- progetto della cartella FAST:"
lfs project -d "$F" 2>&1 | sed -n '1,2p'
FP=$(lfs project -d "$F" 2>/dev/null | awk '{print $1; exit}')
[ -n "${FP:-}" ] && lfs quota -hp "$FP" "$F" 2>&1 | sed -n '1,6p'
echo "-- SCRATCH, utente:"
lfs quota -hu "$USER" /leonardo_scratch/large 2>&1 | sed -n '1,6p'
echo "-- cinQuota (se disponibile):"
if command -v cinQuota >/dev/null 2>&1; then cinQuota 2>&1 | sed -n '1,14p'; else echo "cinQuota non nel PATH della sessione non interattiva"; fi

echo "## 3) prova sulla pulizia: file vecchi FUORI dal perimetro (nessun nome: solo date mtime | atime | ctime e byte)"
echo "-- file sciolti alla radice di \$SCRATCH:"
find "$S" -maxdepth 1 -type f -printf '%TY-%Tm-%Td | %AY-%Am-%Ad | %CY-%Cm-%Cd | %s\n' 2>/dev/null
echo "-- cartelle alla radice di \$SCRATCH fuori dal progetto: data della cartella e dei primi 4 file trovati (profondita' massima 4)"
i=0
for e in "$S"/* "$S"/.[!.]*; do
  [ -d "$e" ] || continue
  b=$(basename "$e")
  case "$b" in data|wearusfm_runs|external) continue ;; esac
  i=$((i+1))
  echo "cartella_$i|data_cartella=$(stat -c %y "$e" | cut -c1-10)"
  find "$e" -maxdepth 4 -type f 2>/dev/null | head -n 4 | while IFS= read -r p; do
    echo "   file|$(stat -c '%y|%x|%z|%s' "$p" | sed -E 's/ [0-9:.]+ \+[0-9]+//g')"
  done
done

echo "## 4) date dentro il perimetro, solo bersagli piccoli (wearusfm_runs 13.865 file, external 96): eta' in giorni interi"
for t in wearusfm_runs external; do
  find "$S/$t" -type f -printf '%T@ %A@ %C@\n' 2>/dev/null | awk -v now="$NOW" -v name="$t" '
    { n++; am = int((now - $1) / 86400); aa = int((now - $2) / 86400); ac = int((now - $3) / 86400);
      if (am > 40) m40++; if (aa > 40) a40++; if (ac > 40) c40++; if (am >= 22) m22++; if (aa >= 22) a22++; if (ac >= 22) c22++;
      if (minm == "" || $1 < minm) minm = $1; if (mina == "" || $2 < mina) mina = $2; if (minc == "" || $3 < minc) minc = $3 }
    END { printf "%s|file=%d|mtime>40g=%d|atime>40g=%d|ctime>40g=%d|mtime>=22g=%d|atime>=22g=%d|ctime>=22g=%d|mtime_min=%s|atime_min=%s|ctime_min=%s\n",
          name, n, m40, a40, c40, m22, a22, c22, strftime("%Y-%m-%d", minm), strftime("%Y-%m-%d", mina), strftime("%Y-%m-%d", minc) }'
done
echo "-- file di wearusfm_runs con mtime oltre 40 giorni, per cartella di secondo livello (conteggio, mtime minimo, atime minimo, ctime minimo)"
find "$S/wearusfm_runs" -type f -mtime +40 -printf '%P %T@ %A@ %C@\n' 2>/dev/null | awk '
  { split($1, a, "/"); k = a[1] "/" a[2]; c[k]++;
    if (!(k in m) || $2 < m[k]) m[k] = $2; if (!(k in x) || $3 < x[k]) x[k] = $3; if (!(k in z) || $4 < z[k]) z[k] = $4 }
  END { for (k in c) printf "%s|file=%d|mtime_min=%s|atime_min=%s|ctime_min=%s\n", k, c[k], strftime("%Y-%m-%d", m[k]), strftime("%Y-%m-%d", x[k]), strftime("%Y-%m-%d", z[k]) }' | sort

echo "## 5) data/processed: campione leggero, i primi 5 file di ogni voce al primo livello (voce|mtime|atime|ctime)"
for d in "$S"/data/processed/*; do
  [ -d "$d" ] || continue
  find "$d" -type f 2>/dev/null | head -n 5 | while IFS= read -r p; do
    echo "$(basename "$d")|$(stat -c '%y|%x|%z' "$p" | sed -E 's/ [0-9:.]+ \+[0-9]+//g')"
  done | sort | uniq -c
done

echo "## 6) coda dell'utente (senza i nomi fuori perimetro): id|nome|stato|trascorso|limite|inizio|partizione|motivo"
Q=$(squeue -u "$USER" -h -o "%i|%j|%T|%M|%l|%S|%P|%r")
echo "$Q" | grep -v -E '^[^|]*\|(mona_|t1_|t2_|evalf_|evalb_)'
echo "job fuori perimetro esclusi dall'elenco: $(echo "$Q" | grep -c -E '^[^|]*\|(mona_|t1_|t2_|evalf_|evalb_)')"

echo "## 7) messaggio del giorno: righe che parlano di scratch o di pulizia"
grep -i -n -E 'scratch|clean|40 day|retention' /etc/motd 2>/dev/null | cut -c1-220 | head -n 12
echo "righe del motd: $(wc -l < /etc/motd 2>/dev/null)"
echo
echo "# fine letture, $(date '+%Y-%m-%d %H:%M:%S %Z')"
