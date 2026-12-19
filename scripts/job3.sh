#!/bin/bash
#SBATCH -p gpu
#SBATCH --ntasks=1
#SBATCH -o logs/%x_%j.log
set -e
D=${PRIVSD_ROOT:?set PRIVSD_ROOT to the working directory}; L=/tmp/privsd_$SLURM_JOB_ID; mkdir -p $L
tar -C $D -cf - env | tar -C $L -xf -; PY=$L/env/bin/python
export OPSDV=$D/OPSD-V PYTHONUNBUFFERED=1 HF_HOME=$D/hf
i=0
for spec in "P8:--paired_t 60" "P8n:--paired_t 250"; do
  n=${spec%%:*}; x=${spec#*:}
  CUDA_VISIBLE_DEVICES=$((2*i)),$((2*i+1)) $PY -m torch.distributed.run --nproc_per_node=2 --master_port=$((29700+i)) \
    $D/code/train_arm.py --arm paired --data $D/latents60 --train_list $D/lists/train.txt --out $D/runs/$n \
    --iters 200 --bs 8 --lr 1.6e-4 --save_every 50 $x > $D/logs/train_$n.log 2>&1 &
  i=$((i+1))
done
wait
i=0
for n in P8 P8n; do bash $D/code/eval_one.sh $n $D/runs/$n/lora_0200.pt $i $PY > $D/logs/eval_$n.log 2>&1 & i=$((i+1)); done
wait
echo JOB_DONE; rm -rf $L
