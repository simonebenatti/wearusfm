date "+%d/%m/%Y %H:%M:%S"; hostname
W=/leonardo_work/IscrB_WearUsFM
echo "== come il login risolve il servizio di accounting e il controller"
getent hosts slurm-slurmdbd.userservices.svc.kube.local 2>&1 | awk '{print "slurmdbd ->", $1}'
getent hosts slurm-controller 2>&1 | awk '{print "controller ->", $1}'
echo "voci kube.local in /etc/hosts: $(grep -c 'kube.local' /etc/hosts 2>/dev/null)"
grep -E '^(nameserver|search)' /etc/resolv.conf 2>/dev/null | head -6
echo "== rete del login (solo prefissi delle interfacce)"
ip -4 -o addr show 2>/dev/null | awk '{print $2, $4}' | sed -E 's/\.[0-9]+\/([0-9]+)$/.x\/\1/' | head -8
echo "== nodi di calcolo Booster: indirizzo di un nodo qualsiasi (prefisso di rete)"
N=$(sinfo -h -p boost_usr_prod -N -o '%N' | head -1); echo "nodo $N"; getent hosts "$N" 2>&1 | awk '{print $1}' | sed -E 's/\.[0-9]+$/.x/'
scontrol show node "$N" 2>/dev/null | tr ' ' '\n' | grep -E '^(NodeAddr|NodeHostName|Version|CfgTRES)=' | sed -E 's/(NodeAddr=[0-9]+\.[0-9]+\.[0-9]+)\.[0-9]+/\1.x/' | tr '\n' ' '; echo
echo "== checkout di campagna contrastivi (nomi) e dimensione dell'ultimo"
ls -1 "$W/wearusfm_campaigns" | grep -i -E 'contrast|cn-' | tail -6
L=$(ls -1 "$W/wearusfm_campaigns" | grep -i -E 'contrast|cn-' | tail -1); [ -n "$L" ] && du -sh "$W/wearusfm_campaigns/$L" 2>/dev/null | awk '{print $1, "'"$L"'"}'
echo "== ssh verso i nodi di calcolo: configurazione lato login (pam_slurm_adopt e' lato nodo, non verificabile da qui)"
grep -ciE 'hostbased' /etc/ssh/ssh_config /etc/ssh/ssh_config.d/* 2>/dev/null | head -4
date "+%H:%M:%S"
