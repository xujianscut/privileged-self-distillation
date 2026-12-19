#!/bin/bash
#SBATCH -p gpu
#SBATCH --ntasks=1
#SBATCH -o logs/%x_%j.log
# usage: sbatch --gpus=N -t HH:MM:SS -J name --export=ALL,MODE=...,ARM=...,EXTRA=... job2.sh
set -e
D=${PRIVSD_ROOT:?set PRIVSD_ROOT to the working directory}; L=/tmp/privsd_$SLURM_JOB_ID; mkdir -p $L
t0=$(date +%s); tar -C $D -cf - env | tar -C $L -xf -; echo "env staged $(( $(date +%s)-t0 ))s"
sed -i "s#$D/env#$L/env#g" $L/env/bin/activate 2>/dev/null || true
PY=$L/env/bin/python; export OPSDV=$D/OPSD-V PYTHONUNBUFFERED=1 HF_HOME=$D/hf PYTHONPATH=$D/code
echo "$L" > $D/logs/envdir_$SLURM_JOB_ID
nvidia-smi --query-gpu=name,memory.used --format=csv
NG=$(nvidia-smi -L | wc -l)
case "$MODE" in
  hold) sleep 340000 ;;
  eval) i=0; for spec in $MODELS; do
          bash $D/code/eval_one.sh ${spec%%=*} ${spec#*=} $i $PY > $D/logs/eval_${spec%%=*}.log 2>&1 &
          i=$((i+1)); done; wait ;;
  train2) while [ ! -f $D/lists/train.txt ]; do sleep 30; done
          i=0; for arm in $ARMS; do
            CUDA_VISIBLE_DEVICES=$((2*i)),$((2*i+1)) $PY -m torch.distributed.run --nproc_per_node=2 --master_port=$((29500+i)) \
              $D/code/train_arm.py --arm $arm --data $D/latents60 --train_list $D/lists/train.txt --out $D/runs/$arm $EXTRA > $D/logs/train_$arm.log 2>&1 &
            i=$((i+1)); done; wait ;;
  train) $PY -m torch.distributed.run --standalone --nproc_per_node=$NG $D/code/train_arm.py --arm $ARM \
           --data $D/latents60 --train_list $D/lists/train.txt --out $D/runs/$ARM $EXTRA ;;
esac
echo JOB_DONE
rm -rf $L
