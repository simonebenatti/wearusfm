"""Conti del revisore su tetto, ore limite, catena piu' lunga e spazio.

Dati: ../comandi/uscite/04_matrix.json (uscita di `finish_submit.py matrix` sul candidato 79077c9f) e le letture
su Leonardo del 29/12/2026 (../leonardo/letture12, letture15, letture16, letture18 e letture19). Nessun accesso alla rete.
Uso: python3 conti_tempi_spazio_20261229.py > conti_tempi_spazio_20261229.txt
"""
import json
from datetime import datetime, timedelta
from fractions import Fraction
from pathlib import Path

HERE = Path(__file__).resolve().parent
m = json.loads((HERE.parent / "comandi/uscite/04_matrix.json").read_text())
cells = {k: v for k, v in m.items() if k != "checkout"}


def hm(seconds):
    s = int(round(seconds))
    return "%d h %02d min %02d s" % (s // 3600, s % 3600 // 60, s % 60)


print("# Conti del revisore (dati: comandi/uscite/04_matrix.json e letture su Leonardo del 29/12/2026)")
print()
print("## 1. Richieste e tetto")
total = sum(v["wall_s"] for v in cells.values())
print("somma dei limiti delle cinque celle: %d s = %s" % (total, hm(total)))
print("GPU-ore richieste: %d x 4 / 3600 = %s" % (total, Fraction(total * 4, 3600)))
print("ore locali richieste: (%d x 32 + %d x 4) / 3600 = %.6f" % (
    total, m["checkout"]["wall_s"], float(Fraction(total * 32 + m["checkout"]["wall_s"] * 4, 3600))))
print("inviluppo con 360 s in piu' per ciascuno dei cinque job GPU: %.4f GPU-ore" % float(Fraction((total + 5 * 360) * 4, 3600)))
for k, v in cells.items():
    print("  %s: limite %s (%.4f GPU-ore), proiezione %s (%.3f GPU-ore), limite del trainer %d s, minimo per il trainer %d s, "
          "tempo che la preparazione puo' consumare %d s, secondi per aggiornamento ammessi dal limite del trainer %.3f" % (
              k, hm(v["wall_s"]), v["wall_s"] / 900, hm(v["projection_s"]), v["projection_s"] / 900, v["trainer_limit_s"],
              v["minimum_trainer_s"], v["trainer_limit_s"] - v["minimum_trainer_s"], v["trainer_limit_s"] / v["updates"]))
projection = sum(v["projection_s"] for v in cells.values())
print("proiezione totale: %.3f s = %.6f GPU-ore" % (projection, projection / 900))
print("secondi per aggiornamento ammessi dopo aver tolto i 266 s di preparazione misurati nel recupero:")
for k, v in cells.items():
    print("  %s: %.3f" % (k, (v["trainer_limit_s"] - 266) / v["updates"]))
print("catene 39.237 + 49.046 senza coda:")
for arm in ("CN", "CR"):
    a, b = cells[arm + "-39237"], cells[arm + "-49046"]
    print("  %s: tempi massimi %s, durate proiettate %s" % (arm, hm(a["wall_s"] + b["wall_s"]), hm(a["projection_s"] + b["projection_s"])))
print("stima con i benchmark: %.6f GPU-ore" % (sum(v["benchmark_s_per_update"] * v["updates"] for v in cells.values()) / 900))
print()
print("## 2. Ora limite di avvio per cella (scadenza meno limite)")
for k, v in m.items():
    d = datetime.fromisoformat(v["deadline"])
    print("  %s: scadenza %s, limite %s, avvio entro %s" % (
        k, d.strftime("%d/%m %H:%M"), hm(v["wall_s"]), (d - timedelta(seconds=v["wall_s"])).strftime("%d/%m %H:%M:%S")))
print()
print("## 3. Ultimo momento utile per l'ingresso in coda di CN-39237, perche' CN-49046 parta entro il 05/01 alle 18:00")
last = datetime.fromisoformat(m["CN-49046"]["deadline"]) - timedelta(seconds=m["CN-49046"]["wall_s"])
first = datetime.fromisoformat(m["CN-39237"]["deadline"]) - timedelta(seconds=m["CN-39237"]["wall_s"])
waits = (("23 h 32 min 58 s, l'attesa del recupero 474339 (27/12 19:43:38 - 28/12 19:16:36)", 23 * 3600 + 32 * 60 + 58),
         ("30 h 46 min, l'attesa di DELTA 513183 alle 17:26 del 29/12, ancora in coda dal 28/12 10:39:58", 30 * 3600 + 46 * 60),
         ("48 h", 48 * 3600))
for label, wait in waits:
    for name, run in (("limite massimo %s" % hm(m["CN-39237"]["wall_s"]), m["CN-39237"]["wall_s"]),
                      ("durata proiettata %s" % hm(m["CN-39237"]["projection_s"]), m["CN-39237"]["projection_s"])):
        start = min(last - timedelta(seconds=2 * wait + run), first - timedelta(seconds=wait))
        print("  attesa %s; CN-39237 con %s: in coda entro %s" % (label, name, start.strftime("%d/%m %H:%M")))
print("  esclusi: checkout, validazioni sul login, tempo dell'operatore fra una fase e l'altra")
print("  catena CN con due attese da 23 h 32 min 58 s e i due limiti massimi: %s" % hm(
    2 * (23 * 3600 + 32 * 60 + 58) + m["CN-39237"]["wall_s"] + m["CN-49046"]["wall_s"]))
print()
print("## 4. Spazio su WORK (quota del progetto 20147512, 1.073.741.824 kB)")
quota = 1073741824
archive = 1517038500
residual = 15 - archive / 1024 ** 3
need = 40 + 10 + residual
print("archivio del recupero senza la ricevuta: %d byte = %.3f GiB; residuo dell'accantonamento di 15 GiB: %.3f GiB" % (
    archive, archive / 1024 ** 3, residual))
print("scenario del documento di GPT: 40 + 10 + %.3f = %.3f GiB da avere liberi" % (residual, need))
readings = (("17:02:52 (letture12)", 17 * 3600 + 2 * 60 + 52, 1006823448),
            ("17:26:01 (letture16)", 17 * 3600 + 26 * 60 + 1, 1006828916),
            ("17:57:33 (letture18)", 17 * 3600 + 57 * 60 + 33, 1006836432),
            ("18:07:52 (letture19)", 18 * 3600 + 7 * 60 + 52, 1006838740))
for when, _, used in readings:
    free = quota - used
    print("  alle %s: usati %d kB, liberi %d kB = %.3f GiB, margine sullo scenario %.3f GiB" % (
        when, used, free, free / 1024 ** 2, free / 1024 ** 2 - need))
print("  alle 16:11 (lettura riferita dalla chat che ha passato l'incarico, non mia): liberi 66.929.104 kB = %.3f GiB" % (66929104 / 1024 ** 2))
(_, t0, u0), (_, t1, u1) = readings[0], readings[-1]
rate = (u1 - u0) / (t1 - t0) * 3600                      # kB per ora
margin_kb = (quota - u1) - need * 1024 ** 2
print("  crescita fra la prima e l'ultima mia lettura: %d kB in %d s = %.1f MiB all'ora = %.3f GiB al giorno" % (
    u1 - u0, t1 - t0, rate / 1024, rate * 24 / 1024 ** 2))
print("  se continua cosi', il margine di %.3f GiB finisce in %.1f ore dall'ultima lettura (estrapolazione lineare fra la prima e l'ultima di quattro letture)" % (
    margin_kb / 1024 ** 2, margin_kb / rate))
print("  con l'impegno della linea 3 contato come i 7,48 GiB stimati per i cinque archivi invece del residuo di 13,587: "
      "40 + 10 + 7,48 = 57,48 GiB, margine %.3f GiB" % ((quota - u1) / 1024 ** 2 - 57.48))
checkout_kb = 216876           # checkout del recupero su WORK, 4.355 file (letture19)
print("  un checkout di campagna occupa %d kB = %.3f GiB (letture19); contando anche quello: 40 + 10 + 7,48 + %.3f = %.3f GiB, margine %.3f GiB" % (
    checkout_kb, checkout_kb / 1024 ** 2, checkout_kb / 1024 ** 2, 57.48 + checkout_kb / 1024 ** 2,
    (quota - u1) / 1024 ** 2 - 57.48 - checkout_kb / 1024 ** 2))
print("  archivi a 19.618 dei tre bracci (letture15, sezione E): CN/C0 = %.5f, CR/C0 = %.5f" % (759165175 / 758433585, 758736984 / 758433585))
print()
print("## 5. Dimensione attesa dei cinque archivi nuovi")
recovery = 1517047259          # 40 file, con la ricevuta (letture15, sezione E)
metrics = 589579734            # metrics.jsonl a 39.237 (letture15, sezione F)
decay = recovery + metrics * (49046 - 39237) / 39237
print("archivio a 39.237: %d byte; archivio a 49.046 stimato scalando le sole metriche: %.0f byte" % (recovery, decay))
print("due archivi a 39.237 e tre a 49.046: %.3f GiB" % ((2 * recovery + 3 * decay) / 1024 ** 3))
print()
print("## 6. Secondi per aggiornamento misurati sulle righe delle metriche (letture15, sezioni I e L)")
print("  colonne: media di t_step_s, mediana di t_step_s, media di t_data_s (attesa dei dati), rapporto fra la media e quella di C0 da solo")
for label, mean, median, data in (("C0 da solo, 5.001-19.618 (67014911, 15/12)", 0.9895, 0.9637, 0.0064),
                                  ("C0 da solo, 19.619-39.237 (474339, 28-29/12)", 0.9899, 0.9609, 0.0062),
                                  ("CN con CR accanto, 5.001-19.618 (21714, 16/12)", 1.0582, 0.9675, 0.0735),
                                  ("CR con CN accanto, 5.001-19.618 (21716, 16/12)", 1.1083, 0.9718, 0.1248)):
    print("  %s: %.4f s | %.4f s | %.4f s | %.3f" % (label, mean, median, data, mean / 0.9895))
print("  la mediana e' quasi uguale nei quattro casi: la differenza fra le medie sta nelle attese dei dati")
