#!/bin/sh
set -eu
cd "$(dirname "$0")"
py=${PYTHON:-python3}
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
case "${1:-probe}" in
    smoke) exec "$py" -u bh1_delta.py probe --target "${TARGET:-VEGF}" --device "${DEVICE:-cuda}" --recycles "${RECYCLES:-3}" ;;
    probe|af3) exec "$py" -u bh1_delta.py "${1:-probe}" --target "${TARGET:-VEGF}" --device "${DEVICE:-cuda}" --recycles "${RECYCLES:-3}" ;;
    esmc) exec "$py" -u bh1_delta.py esmc --target "${TARGET:-VEGF}" ;;
    *) echo 'usage: sh run_bh1.sh [smoke|probe|af3|esmc]' >&2; exit 2 ;;
esac
