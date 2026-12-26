# Solo nomi (find senza stat sui file). Argomento: cartella radice e voci.
export LC_ALL=C
R=$1; shift
cd "$R" || exit 3
for v in "$@"; do timeout 100 find "$v" -type f -printf '%p\n' || echo "INTERROTTO $v"; done | gzip -c
