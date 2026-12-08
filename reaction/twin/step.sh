# usage: step.sh MODEL N SEED ROUNDS  -- advance one model's replay by ~150 s
cd "$(dirname "$0")"; ROUNDS=$4 BUDGET=${BUDGET:-140} python3 final_replay.py $1 $2 $3 >> out_$1_$2_$3_r$4.log 2>&1; tail -2 out_$1_$2_$3_r$4.log
