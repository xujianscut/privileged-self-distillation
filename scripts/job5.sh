#!/bin/bash
#SBATCH -p gpu
#SBATCH --ntasks=1
#SBATCH -o logs/%x_%j.log
# revision runs (LoRA replicas synchronised). MODE=smoke|A|B|C
set -e
D=${PRIVSD_ROOT:?set PRIVSD_ROOT to the working directory}; L=/tmp/privsd_$SLURM_JOB_ID; mkdir -p $L
t0=$(date +%s); tar -C $D -cf - env | tar -C $L -xf -; echo "env staged $(( $(date +%s)-t0 ))s"
PY=$L/env/bin/python; export OPSDV=$D/OPSD-V PYTHONUNBUFFERED=1 HF_HOME=$D/hf
C=$D/code; R=$D/rev; mkdir -p $R/runs $R/eval $R/fixed $R/harm $R/rec1 $R/rec2 $D/logs
REL=$D/OPSD-V/checkpoints/opsdv_self_forcing_lora.pt
train() {  # name gpus extra...
  local n=$1 g=$2; shift 2; local np=$(echo $g | tr ',' '\n' | wc -l)
  CUDA_VISIBLE_DEVICES=$g $PY -m torch.distributed.run --nproc_per_node=$np --master_port=$((29800 + $(echo $n | cksum | cut -d" " -f1) % 150)) \
    $C/train_arm.py --data $D/latents60 --train_list $D/lists/train.txt --out $R/runs/$n --iters 200 --bs 8 --save_every 50 "$@" > $D/logs/rev_train_$n.log 2>&1
}
fixed() {  # name gpu lora(or none)
  local n=$1 g=$2 lp=$3 LA=""; [ "$lp" != none ] && LA="--lora_path $lp"
  CUDA_VISIBLE_DEVICES=$g $PY $C/measure_fixed.py --mode eval --data $D/latents60 --list $D/lists/measure.txt --rec $R/rec2 --out $R/fixed/$n/set2 $LA
}
fixed1() {
  local n=$1 g=$2 lp=$3 LA=""; [ "$lp" != none ] && LA="--lora_path $lp"
  CUDA_VISIBLE_DEVICES=$g $PY $C/measure_fixed.py --mode eval --data $D/latents --rec $R/rec1 --out $R/fixed/$n/set1 $LA
}
harm() {
  local n=$1 g=$2 lp=$3 LA=""; [ "$lp" != none ] && LA="--lora_path $lp"
  CUDA_VISIBLE_DEVICES=$g $PY $C/harm.py --data $D/latents60 --lists $D/lists/measure.txt,$D/lists/gen.txt --out $R/harm/$n $LA
}
evalm() {  # gen + feats + own-rollout H, into rev/eval
  local n=$1 g=$2 lp=$3
  sed "s#\$D/eval/#$R/eval/#g" $C/eval_one.sh > $L/eval_one.sh
  bash $L/eval_one.sh $n $lp $g $PY
}
case "$MODE" in
  smoke)
    CUDA_VISIBLE_DEVICES=0,1 $PY -m torch.distributed.run --nproc_per_node=2 --master_port=29811 $C/train_arm.py --arm post \
      --data $D/latents60 --train_list $D/lists/train.txt --out $R/smoke_post --iters 2 --bs 2 --save_every 100 > $D/logs/rev_smoke_train.log 2>&1 &
    ( CUDA_VISIBLE_DEVICES=2 $PY $C/measure_fixed.py --mode record --data $D/latents60 --list $D/lists/measure.txt --rec $R/smoke_rec --n 1 --K 2 &&
      CUDA_VISIBLE_DEVICES=2 $PY $C/measure_fixed.py --mode eval --data $D/latents60 --list $D/lists/measure.txt --rec $R/smoke_rec --out $R/smoke_fixed --n 1 --K 2 --lora_path $REL ) > $D/logs/rev_smoke_fixed.log 2>&1 &
    CUDA_VISIBLE_DEVICES=3 $PY $C/harm.py --data $D/latents60 --lists $D/lists/measure.txt --out $R/smoke_harm --n 1 --c0 5 --c1 6 > $D/logs/rev_smoke_harm.log 2>&1 &
    wait ;;
  A)  # SNIS and uniform arms (2 GPUs each), then their evaluation
    train post 0,1 --arm post --lr 2e-5 & train unif 2,3 --arm unif --lr 2e-5 & wait
    for n in post unif; do :; done
    (evalm post 0 $R/runs/post/lora_0200.pt > $D/logs/rev_eval_post.log 2>&1) &
    (evalm unif 1 $R/runs/unif/lora_0200.pt > $D/logs/rev_eval_unif.log 2>&1) &
    (fixed post 2 $R/runs/post/lora_0200.pt > $D/logs/rev_fixed_post.log 2>&1) &
    (fixed unif 3 $R/runs/unif/lora_0200.pt > $D/logs/rev_fixed_unif.log 2>&1) &
    wait ;;
  B)  # unpaired, unpaired 8x lr, paired 8x lr (1 GPU each) + base/release measurements on GPU 3
    train prior 0 --arm prior --lr 2e-5 & train prior8 1 --arm prior --lr 1.6e-4 & train P8 2 --arm paired --paired_t 60 --lr 1.6e-4 &
    ( CUDA_VISIBLE_DEVICES=3 $PY $C/measure_fixed.py --mode record --data $D/latents --rec $R/rec1 &&
      CUDA_VISIBLE_DEVICES=3 $PY $C/measure_fixed.py --mode record --data $D/latents60 --list $D/lists/measure.txt --rec $R/rec2 &&
      fixed1 base 3 none && fixed1 release 3 $REL && fixed base 3 none && fixed release 3 $REL &&
      harm base 3 none && harm release 3 $REL ) > $D/logs/rev_gpu3.log 2>&1 &
    wait
    for n in prior prior8 P8; do :; done
    (evalm prior 0 $R/runs/prior/lora_0200.pt; fixed prior 0 $R/runs/prior/lora_0200.pt) > $D/logs/rev_eval_prior.log 2>&1 &
    (evalm prior8 1 $R/runs/prior8/lora_0200.pt; fixed prior8 1 $R/runs/prior8/lora_0200.pt) > $D/logs/rev_eval_prior8.log 2>&1 &
    (evalm P8 2 $R/runs/P8/lora_0200.pt; fixed P8 2 $R/runs/P8/lora_0200.pt) > $D/logs/rev_eval_P8.log 2>&1 &
    (harm prior 3 $R/runs/prior/lora_0200.pt; harm prior8 3 $R/runs/prior8/lora_0200.pt; harm P8 3 $R/runs/P8/lora_0200.pt) > $D/logs/rev_harm_trained.log 2>&1 &
    wait ;;
  C)  # 8x-lr arms at iteration 150 (the paired run diverges after iteration 160)
    (evalm P8_150 0 $R/runs/P8/lora_0150.pt; fixed P8_150 0 $R/runs/P8/lora_0150.pt) > $D/logs/rev_eval_P8_150.log 2>&1 &
    (evalm prior8_150 1 $R/runs/prior8/lora_0150.pt; fixed prior8_150 1 $R/runs/prior8/lora_0150.pt) > $D/logs/rev_eval_prior8_150.log 2>&1 &
    (harm P8_150 2 $R/runs/P8/lora_0150.pt) > $D/logs/rev_harm_P8_150.log 2>&1 &
    (harm prior8_150 3 $R/runs/prior8/lora_0150.pt) > $D/logs/rev_harm_prior8_150.log 2>&1 &
    wait
    (cd $R && $PY $C/dw.py P8_150=$R/runs/P8/lora_0150.pt prior8_150=$R/runs/prior8/lora_0150.pt && mv dw.json dw150.json) ;;
esac
echo JOB_DONE; rm -rf $L
