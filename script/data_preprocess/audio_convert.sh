for i in 0 1 2 3 4 5 6 7; do
  CUDA_VISIBLE_DEVICES=$i nohup python script/data_preprocess/audio_convert.py \
    --n 16 --gpu 0 --shard $i --num-shards 8 >  /home/w-4090/projects/audio_edit/data/log/data_preprocess/svc_full_$i.log 2>&1 &
done