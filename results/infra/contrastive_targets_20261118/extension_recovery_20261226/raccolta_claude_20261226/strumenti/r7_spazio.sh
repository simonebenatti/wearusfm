export LC_ALL=C
echo "# host $(hostname) data $(date '+%Y-%m-%d %H:%M:%S %Z')"
echo "## quota WORK (progetto)"; lfs quota -hp 20147512 /leonardo_work/IscrB_WearUsFM 2>&1 | head -6
echo "## quota HOME"; lfs quota -hu "$USER" "$HOME" 2>&1 | head -5
echo "## saldo"; saldo -b 2>&1 | grep -v -i -E 'password|expire' | head -20
echo "## prenotazioni"; scontrol show reservation 2>&1 | grep -E 'ReservationName|StartTime|Nodes=|NodeCnt|Flags|State=|PartitionName' | cut -c1-200 | head -40
echo "## partizione boost_usr_prod"; scontrol show partition boost_usr_prod 2>&1 | grep -E 'State=|MaxTime|MaxNodes|AllowQos|QoS=|TotalNodes|DefaultTime' | cut -c1-220
echo "## partizione lrd_all_serial"; scontrol show partition lrd_all_serial 2>&1 | grep -E 'State=|MaxTime|QoS=|TotalNodes' | cut -c1-220
echo "## nodi per stato"; sinfo -h -p boost_usr_prod -o '%T %D' | sort | uniq -c | awk '{print $2,$3}'
echo "## priorita' del nostro job in coda"; squeue -h -u "$USER" -o '%i|%j|%T|%Q|%V|%r' | grep -v -E '\|(mona_|t1_|t2_|evalf_|evalb_)'
