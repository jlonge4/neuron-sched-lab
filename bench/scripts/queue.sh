#!/bin/bash
cd ~/schedval
for sv in burst:0 burst:1 bucket_padding:0 bucket_padding:1 bucket_padding:2 long_prompt_chunking:0 long_prompt_chunking:1 prefix_caching:0 prefix_caching:1 prefix_caching:2 max_model_len_admission:0 max_model_len_admission:1 max_model_len_admission:2 steady_4rps:0 steady_4rps:2; do
  s=${sv%:*}; v=${sv#*:}
  [ -f hw/${s}__${v}.json ] && continue
  echo "$(date +%T) start $s $v" >> hw/queue.log
  ./run.sh $s $v ${s}__${v}
  echo "$(date +%T) done $s $v $(tail -1 hw/${s}__${v}.log)" >> hw/queue.log
done
echo ALLDONE >> hw/queue.log
