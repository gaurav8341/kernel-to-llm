#!/usr/bin/env bash
set -u
cd "$(dirname "$0")/../.." || exit 1
S="$(cd "$(dirname "$0")" && pwd)"
M=$(cat "$S/metrics-regfile.txt")
OUT=$S/ncu-sweep-regfile.csv
echo "variant,N,block,metric,unit,value" > $OUT
real() {
  local v=$1 n=$2 b=$3 kre=$4 only=$5 reps=${6:-1} pblock=${7:-$3}
  echo "### $v N=$n block=$b" >&2
  ncu --csv --clock-control none --kernel-name "regex:$kre" \
      --launch-skip 1 --launch-count 1 --metrics "$M" \
      ./bin/sgemm_probe --sizes $n --blocks $pblock --only $only $( [ "$only" = tiled ] || echo --no-verify ) --reps $reps 2>/dev/null \
  | python3 -I -c '
import csv,sys
v,n,b=sys.argv[1:4]
r=csv.reader(sys.stdin); hdr=None; w=csv.writer(sys.stdout)
for row in r:
    if not row: continue
    if row[0]=="ID": hdr=row; continue
    if hdr is None: continue
    d=dict(zip(hdr,row))
    if not d.get("Metric Name"): continue
    w.writerow([v,n,b,d["Metric Name"],d["Metric Unit"],d["Metric Value"].replace(",","")])
' "$v" "$n" "$b" >> $OUT
}
for b in 8x32 16x8 16x16 32x8 32x16 32x32; do real naive 2048 $b sgemmNaiveKernel naive; done
for n in 512 1024 2048 4096; do real naive $n 32x32 sgemmNaiveKernel naive; done
# cuBLAS picks its own geometry; 128x128 is the label, 32x32 is only what the
# probe needs to launch. reps 3 guarantees a warm launch after --launch-skip 1.
real cublas 2048 128x128 ampere_sgemm tiled 3 32x32
echo "DONE rows=$(( $(wc -l < $OUT) - 1 ))" >&2
