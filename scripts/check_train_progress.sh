#!/usr/bin/env bash
for run in \
    runs/exo_to_ego_lora_v2 \
    runs/exo_to_ego_lora_full_v3 \
    runs/exo_to_ego_lora_multiscene; do
    if [ ! -f "$run/train_loss.json" ]; then
        echo "$run: no log yet"
        continue
    fi
    python3 -c "
import json
with open('$run/train_loss.json') as f:
    d = json.load(f)
r = d[-1]
step = r.get('step', '?')
loss = r.get('flow_mse', r.get('loss', '?'))
ckpts = len([x for x in __import__('os').listdir('$run') if x.endswith('.pt')])
print(f'$run: step={step}, loss={loss:.5f}, ckpts={ckpts}')
"
done
