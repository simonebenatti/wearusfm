cd /Users/simonebenatti/wearusfm_local/review_spatial_20261229/wt
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 PYTHONPATH=src:scripts:tests/cpu
for n in v1_indip v2_nullo; do perl -e 'alarm 290; exec @ARGV' ~/.venvs/wearusfm-tok/bin/python /Users/simonebenatti/wearusfm_local/review_spatial_20261229/verifica_segnale/$n.py > /Users/simonebenatti/wearusfm_local/review_spatial_20261229/verifica_segnale/$n.out.txt 2>&1; echo "$n codice $?"; done
zsh /Users/simonebenatti/wearusfm_local/review_spatial_20261229/verifica_segnale/riesegui.sh maschere/b2_controlli.py maschere/c_scarto.py maschere/e_bordi.py ordine/s7_dinamica.py maschere/d_scala.py maschere/d_ricetta.py maschere/d_c0.py ordine/s5_costo_gradiente.py
