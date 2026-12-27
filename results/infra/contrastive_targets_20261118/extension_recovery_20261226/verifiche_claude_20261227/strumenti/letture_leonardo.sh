date "+# letture in sola lettura, %d/%m/%Y %H:%M:%S CET"
W=/leonardo_work/IscrB_WearUsFM; S=/leonardo_scratch/large/userexternal/$USER
echo "## coda (solo job del progetto)"; squeue -h -u "$USER" -o "%i|%j|%P|%T|%M|%l|%S|%r" | grep -v -E "\|(mona_|t1_|t2_|evalf_|evalb_)"
echo "## contabilita'"; sacct -X -n -P -j 110748,426432,429667,465234,466739 -o JobIDRaw,JobName,State,ExitCode,Start,End,ElapsedRaw
echo "## prenotazioni"; scontrol show reservation -o 2>/dev/null | grep -o -E "StartTime=[^ ]+|EndTime=[^ ]+|NodeCnt=[^ ]+|PartitionName=[^ ]+|Flags=[^ ]+" | paste - - - - -
echo "## saldo (ore locali)"; timeout 40 saldo -b 2>/dev/null | grep -E "account|WearUsFM"
echo "## quota WORK (kB usati, limite)"; lfs quota -p 20147512 $W 2>/dev/null | tail -1
echo "## destinazioni e ref di deploy"; for d in $W/wearusfm_campaigns/contrastive-c0-recovery-20261226 $W/wearusfm_runs/archive/contrastive-c0-recovery-20261226 $S/wearusfm_runs/contrastive-c0-recovery-20261226; do [ -e "$d" ] && echo "ESISTE $d" || echo "assente $d"; done; echo "ref: $(git -C $W/wearusfm for-each-ref --format='%(refname)' 'refs/heads/deploy/contrastive-c0*' | wc -l)"
echo "## sha256 di ricevute, audit e genitore"; cd $W/wearusfm_runs && sha256sum archive/contrastive-extension-20261216/C0/39237/phase_receipt.json archive/contrastive_targets_long_20261203/C0/19618/phase_receipt.json archive/contrastive_targets_long_20261203/C0/19618/summary.json archive/contrastive_targets_long_20261203/C0/19618/checkpoint.pt
echo "## fine $(date +%H:%M:%S)"
