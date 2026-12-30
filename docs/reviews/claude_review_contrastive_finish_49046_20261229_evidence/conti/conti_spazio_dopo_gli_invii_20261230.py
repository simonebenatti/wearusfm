"""Conti del riscontro del 30/12/2026 dopo gli invii: spazio su WORK e calendario. Solo aritmetica, nessuna lettura."""
from datetime import datetime
from fractions import Fraction

QUOTA = 1_073_741_824  # kB, quota del progetto 20147512 su WORK
KB_GIB = 1_048_576
BYTE_GIB = 2**30
letture = [  # (quando, kB usati, chi legge)
    ("2026-12-29T18:07:52", 1_006_838_740, "Claude, letture19"),
    ("2026-12-30T12:21:48", 1_007_100_348, "GPT, prima del checkout (submissions.json)"),
    ("2026-12-30T12:23:40", 1_007_318_516, "GPT, prima di C0 a 49.046"),
    ("2026-12-30T12:25:12", 1_007_318_764, "GPT, prima di CN a 39.237"),
    ("2026-12-30T12:25:41", 1_007_318_832, "GPT, prima di CR a 39.237"),
    ("2026-12-30T12:34:58", 1_007_320_696, "Claude, letture20"),
    ("2026-12-30T12:38:03", 1_007_321_416, "Claude, letture21 (script dalle 12:37:56 alle 12:38:11)"),
]
delta_scritti = Fraction(941_033_608 + 1_705_850_933, BYTE_GIB)  # byte confermati da GPT per DELTA
c0_scritti = Fraction(1_517_038_500, BYTE_GIB)  # archivio del recupero 474339
riserve = (10 - delta_scritti) + (15 - c0_scritti) + Fraction(3, 4)  # DELTA, linea 3, DELTA19
soglia_documento = Fraction(63_587, 1000)
print(f"byte di DELTA gia' scritti: {float(delta_scritti):.6f} GiB; archivio del recupero: {float(c0_scritti):.6f} GiB")
print(f"accantonamenti residui con la prima via: {float(riserve):.6f} GiB (DELTA {float(10 - delta_scritti):.6f}, linea 3 {float(15 - c0_scritti):.6f}, DELTA19 0,75)")
print("quando | usati kB | liberi kB | liberi GiB | margine sui 63,587 | netto con la prima via | margine sui 40")
for quando, usati, chi in letture:
    liberi = Fraction(QUOTA - usati, KB_GIB)
    netto = liberi - riserve
    print(f"{quando} | {usati} | {QUOTA - usati} | {float(liberi):.4f} | {float(liberi - soglia_documento):+.4f} | {float(netto):.4f} | {float(netto - 40):+.4f} | {chi}")
t = lambda s: datetime.fromisoformat(s)
(q0, u0, _), (q1, u1, _) = letture[0], letture[1]
secondi = (t(q1) - t(q0)).total_seconds()
deriva = Fraction(u1 - u0, KB_GIB) / Fraction(int(secondi), 86400)
print(f"deriva fra il 29/12 18:07:52 e il 30/12 12:21:48 (senza il checkout): {u1 - u0} kB in {int(secondi)} s = {float(deriva):.4f} GiB al giorno")
(q2, u2, _), (q3, u3, _) = letture[4], letture[6]
s2 = (t(q3) - t(q2)).total_seconds()
print(f"deriva fra le 12:25:41 e le 12:38:03 del 30/12: {u3 - u2} kB in {int(s2)} s = {float(Fraction(u3 - u2, KB_GIB) / Fraction(int(s2), 86400)):.4f} GiB al giorno")
print(f"occupazione aggiunta dal checkout secondo le letture di GPT: {letture[2][1] - letture[1][1]} kB = {(letture[2][1] - letture[1][1]) / KB_GIB:.4f} GiB (du del checkout: 217.152 kB)")
margine = Fraction(QUOTA - u3, KB_GIB) - riserve - 40
giorni = margine / deriva
print(f"margine netto alle 12:38: {float(margine):.4f} GiB; alla deriva misurata dura {float(giorni):.2f} giorni, cioe' fino a circa {datetime.fromtimestamp(t(q3).timestamp() + float(giorni) * 86400).strftime('%d/%m/%Y %H:%M')}")
print("--- calendario dei due invii finali")
for braccio, invio, limite, max_h, prev_gpu_h in (("CN", "2026-12-30T12:25:34", "2027-01-05T18:00:00", Fraction(39000, 3600), 24.508465), ("CR", "2026-12-30T12:26:02", "2027-01-05T18:10:00", Fraction(38100, 3600), 25.526979)):
    ore = Fraction(int((t(limite) - t(invio)).total_seconds()), 3600)
    print(f"{braccio}: dall'invio del genitore ({invio[11:]} del 30/12) al limite di avvio del figlio ({limite[8:10]}/01 {limite[11:16]}) {float(ore):.2f} h; due attese in media sotto {float((ore - max_h) / 2):.2f} h con il limite massimo del genitore ({float(max_h):.2f} h), sotto {float((ore - Fraction(prev_gpu_h / 4).limit_denominator(10**6)) / 2):.2f} h con la durata prevista ({prev_gpu_h / 4:.2f} h)")
print(f"DELTA 513183 in coda dal 28/12 10:39:58: alle 12:38 del 30/12 sono {(t('2026-12-30T12:38:03') - t('2026-12-28T10:39:58')).total_seconds() / 3600:.2f} h")
print(f"crescita della priorita' per eta': 20000 punti in 7 giorni = {20000 / 168:.2f} punti all'ora")
print(f"GPU-ore richieste dai tre invii: {19800 / 900 + 39000 / 900 + 38100 / 900:.6f}; residue per i due finali: {19800 / 900 + 19200 / 900:.6f}; totale {135900 / 900:.1f}")
