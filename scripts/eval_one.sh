#!/bin/bash
# usage: eval_one.sh NAME LORA_PATH(or none) GPU PY   -> gen + feats + measure for one model
D=${PRIVSD_ROOT:?set PRIVSD_ROOT to the working directory}; NAME=$1; LP=$2; export CUDA_VISIBLE_DEVICES=$3; PY=$4
export OPSDV=$D/OPSD-V PYTHONUNBUFFERED=1 HF_HOME=$D/hf
LA=""; [ "$LP" != "none" ] && LA="--lora_path $LP"
LM=""; [ "$LP" != "none" ] && LM="--lora --lora_path $LP"
mkdir -p $D/eval/$NAME
if [ "$NAME" = "real" ]; then
  $PY $D/code/feats.py --data $D/latents60 --list $D/lists/gen.txt --out $D/eval/real/feats --real
else
  $PY $D/code/gen_eval.py --data $D/latents60 --list $D/lists/gen.txt --out $D/eval/$NAME/gen $LA
  $PY $D/code/feats.py --data $D/latents60 --list $D/lists/gen.txt --gen $D/eval/$NAME/gen --out $D/eval/$NAME/feats
  $PY $D/code/measure.py --latents $D/latents60 --list $D/lists/measure.txt --out $D/eval/$NAME/measure --K 8 --n 16 $LM
fi
echo EVAL_DONE $NAME
