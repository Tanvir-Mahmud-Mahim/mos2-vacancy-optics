#!/bin/bash
# Reproduce the calculations of the revised paper
# "Sub-gap optical absorption of sulfur vacancies in monolayer MoS2".
#
# Every DFT step is long (minutes to hours on a few CPU cores). Each run
# writes one file, and existing files are not recomputed. The archived
# results (Zenodo, see README.md) can be unpacked into data/ instead; then
# only step 6 is needed to rebuild the numbers, tables and figures.
set -e
export OMP_NUM_THREADS=${OMP_NUM_THREADS:-2}
cd "$(dirname "$0")"
P=python3
E=data/exact
A=$E/arr
C=$E/check
B=data/bse_runs
# run NAME NX KSCF KOPT JSON OUTDIR [options]: one structure with exact_optics_run.py
run() { local name=$1 nx=$2 kscf=$3 kopt=$4 kw=$5 out=$6; shift 6
        [ -f "$out/$name.npz" ] || $P scripts/exact_optics_run.py "$name" "$nx" "$kscf" "$kopt" "$kw" "$out" "$@"; }

echo "[1/6] Pristine layer and one vacancy in 3x3 to 6x6 cells"
run prim  1 12 24 '{}' $E
run v1_N3 3 4 8 '{"sites":[13]}' $E
run v1_N4 4 2 6 '{"sites":[31]}' $E
run v1_N5 5 2 6 '{"sites":[37]}' $E
run v1_N6 6 2 4 '{"sites":[46]}' $E
$P scripts/size_convergence.py

echo "[2/6] Vacancy pairs and triples in 5x5 cells (sites from scripts/vacancy_sites.py 5)"
run single      5 2 2 '{"sites":[37]}' $A
run pair_s1     5 2 2 '{"sites":[19,37]}' $A
run pair_s2     5 2 2 '{"sites":[4,37]}' $A
run pair_s3     5 2 2 '{"sites":[1,37]}' $A
run pair_s4     5 2 2 '{"sites":[10,37]}' $A
run pair_vert   5 2 2 '{"sites":[37,38]}' $A
run tri_compact 5 2 2 '{"sites":[19,22,37]}' $A
run tri_line    5 2 2 '{"sites":[19,37,55]}' $A
run tri_spread  5 2 2 '{"sites":[10,37,46]}' $A

echo "[3/6] Random displacements and relaxation"
run prist_r04       5 2 2 '{"rattle":0.04,"seed":5}' $A
run single_r02a     5 2 2 '{"sites":[37],"rattle":0.02,"seed":1}' $A
run single_r02b     5 2 2 '{"sites":[37],"rattle":0.02,"seed":2}' $A
run single_r04a     5 2 2 '{"sites":[37],"rattle":0.04,"seed":3}' $A
run single_r04b     5 2 2 '{"sites":[37],"rattle":0.04,"seed":4}' $A
run pair_s1_r02     5 2 2 '{"sites":[19,37],"rattle":0.02,"seed":6}' $A
run pair_s4_r02     5 2 2 '{"sites":[10,37],"rattle":0.02,"seed":7}' $A
run tri_compact_r02 5 2 2 '{"sites":[19,22,37],"rattle":0.02,"seed":8}' $A
run prim_relaxed        1 12 24 '{}' $C --relax=0.01
run single_relaxed      5 2 2 '{"sites":[37]}' $A --relax=0.1
run pair_s1_relaxed     5 2 2 '{"sites":[19,37]}' $A --relax=0.1
run pair_vert_relaxed   5 2 2 '{"sites":[37,38]}' $A --relax=0.1
run tri_compact_relaxed 5 2 2 '{"sites":[19,22,37]}' $A --relax=0.1

echo "[4/6] Tests of the approximations"
run single_k3      5 2 3 '{"sites":[37]}' $C
run pair_s1_k3     5 2 3 '{"sites":[19,37]}' $C
run pair_vert_k3   5 2 3 '{"sites":[37,38]}' $C
run tri_compact_k3 5 2 3 '{"sites":[19,22,37]}' $C
run single_relaxed_k6    5 2 6 "{\"sites\":[37],\"positions_npz\":\"$A/single_relaxed.npz\"}" $C
run pair_vert_relaxed_k6 5 2 6 "{\"sites\":[37,38],\"positions_npz\":\"$A/pair_vert_relaxed.npz\"}" $C
run v1_N4_spin 4 2 6 '{"sites":[31],"spinpol":true}' $C
run single_m1  5 2 2 '{"sites":[37],"spinpol":true,"charge":-1}' $C
for f in pair_s1_relaxed pair_vert_relaxed tri_compact_relaxed; do cp -n $A/$f.npz $C/; done
$P scripts/eta_spin_checks.py
$P scripts/soc_levels.py
$P scripts/soc_levels.py prim
$P scripts/transition_decomp.py 4 2 6 31 data/transition_decomp_4x4.json
$P scripts/transition_decomp.py 5 2 2 37 data/decomp_single5.json
$P scripts/transition_decomp.py 5 2 2 37 data/decomp_single5_relaxed.json $A/single_relaxed.npz $C/prim_relaxed.npz
$P scripts/transition_decomp.py 5 2 2 37,38 data/decomp_vert.json
$P scripts/transition_decomp.py 5 2 2 37,38 data/decomp_vert_relaxed.json $A/pair_vert_relaxed.npz $C/prim_relaxed.npz
for n in vert vert_relaxed single5; do $P scripts/decomp_pairs.py data/decomp_$n.json data/decomp_pairs_$n.json; done
$P scripts/mirror_parity.py 5 2 37,38 data/mirror_vert.json
$P scripts/mirror_parity.py 5 2 37,38 data/mirror_vert_relaxed.json $A/pair_vert_relaxed.npz $C/prim_relaxed.npz

echo "[5/6] Electron-hole attraction (model Bethe-Salpeter equation)"
$P scripts/exciton_wannier.py
REL="\"positions_npz\":\"$C/prim_relaxed.npz\",\"host\":\"relaxed\""
for k in 24 30 36 48; do
  [ -f $B/prim_rel_k$k.pkl ] || $P scripts/bse_collect.py prim_rel_k$k 1 12 $k "{$REL}" $B 0.8 0.8
done
[ -f $B/prim_k30.pkl ]   || $P scripts/bse_collect.py prim_k30 1 12 30 '{}' $B 0.8 0.8
[ -f $B/single_rel.pkl ] || $P scripts/bse_collect.py single_rel 5 2 6 "{\"sites\":[37],\"positions_npz\":\"$A/single_relaxed.npz\",\"host\":\"relaxed\"}" $B 0.8 0.8
[ -f $B/vert_rel.pkl ]   || $P scripts/bse_collect.py vert_rel 5 2 6 "{\"sites\":[37,38],\"positions_npz\":\"$A/pair_vert_relaxed.npz\",\"host\":\"relaxed\"}" $B 0.8 0.8
[ -f $B/pair1_rel.pkl ]  || $P scripts/bse_collect.py pair1_rel 5 2 6 "{\"sites\":[19,37],\"positions_npz\":\"$A/pair_s1_relaxed.npz\",\"host\":\"relaxed\"}" $B 0.8 0.8
$P scripts/bse_analysis.py $B
$P scripts/bse_checks.py $B

echo "[6/6] Analysis, numbers, tables and figures"
$P scripts/arrangement.py $A $E
$P scripts/window_sensitivity.py
$P scripts/combine_checks.py
$P scripts/vert_levels.py
$P scripts/charged_analysis.py
$P scripts/gen_revision_tables.py
for f in fig_graphical_abstract fig_size fig_arrangement fig_bse figS_optics_validation figS_decomp fig2_ml fig_ablation fig_mlgap; do
  $P scripts/$f.py
done
echo "done"
