#!/bin/bash
#SBATCH -p gpu
#SBATCH --ntasks=1
#SBATCH -o logs/%x_%j.log
set -e
D=${PRIVSD_ROOT:?set PRIVSD_ROOT to the working directory}; L=/tmp/privsd_$SLURM_JOB_ID; mkdir -p $L
tar -C $D -cf - env | tar -C $L -xf -; PY=$L/env/bin/python
export OPSDV=$D/OPSD-V PYTHONUNBUFFERED=1 HF_HOME=$D/hf
i=0
for spec in "base=" "prior=$D/runs/prior/lora_0200.pt" "release=$D/OPSD-V/checkpoints/opsdv_self_forcing_lora.pt" "P8=$D/runs/P8/lora_0200.pt"; do
  n=${spec%%=*}; lp=${spec#*=}; LA=""; [ -n "$lp" ] && LA="--lora_path $lp"
  CUDA_VISIBLE_DEVICES=$i $PY $D/code/harm.py --data $D/latents60 --lists $D/lists/measure.txt,$D/lists/gen.txt --out $D/harm/$n $LA > $D/logs/harm_$n.log 2>&1 &
  i=$((i+1))
done
wait; echo JOB_DONE; rm -rf $L
