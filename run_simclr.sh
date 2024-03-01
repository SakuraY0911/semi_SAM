#!/bin/bash

source activate yepy37
# dataset=mmwhs
dataset=hippo

# notice: when load saved models, remember to check whether true model is loaded
python main_simclr.py --batch_size 16 --dataset ${dataset} -e 100 \
       # --load_saved_model \