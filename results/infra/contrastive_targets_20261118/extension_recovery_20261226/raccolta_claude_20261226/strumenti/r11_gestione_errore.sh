export LC_ALL=C
B=/leonardo/prod/build/libraries/cineca-ai/4.3.0/none/BA_WORK/cineca-ai-4.3.0/work-dir/000002/000000_cineca-ai/work/sources/pytorch/torch/csrc/distributed/c10d
echo "# host $(hostname) data $(date '+%Y-%m-%d %H:%M:%S %Z')"
echo "## macro e valori (hpp)"; grep -n -A12 -E 'enum ErrorHandlingMode' $B/ProcessGroupNCCL.hpp; grep -n -E 'define SHOULD_(CLEAN_UP|TEAR_DOWN)' -A1 $B/ProcessGroupNCCL.hpp; grep -n -A2 'kProcessGroupNCCLDefaultTimeout =' $B/ProcessGroupNCCL.hpp
echo "## scelta della modalita' (cpp)"; grep -n -B1 -A3 -E 'asyncErrorHandling_ = static_cast' $B/ProcessGroupNCCL.cpp
echo "## variabili NCCL impostate nel job?"; grep -n -E 'NCCL|TORCH_' /leonardo_work/IscrB_WearUsFM/wearusfm_campaigns/contrastive-extension-20261216/scripts/setup_env.sh /leonardo_work/IscrB_WearUsFM/wearusfm_campaigns/contrastive-extension-20261216/scripts/slurm/contrastive_extension*.sbatch 2>/dev/null | cut -c1-200; echo "(fine ricerca variabili)"
echo "## QoS"; sacctmgr -n -P show qos boost_usr_prod,normal,boost_qos_dbg format=Name,MaxWall,MaxTRESPU%60,MaxJobsPU,MaxSubmitPU,GrpTRES%60 2>&1
