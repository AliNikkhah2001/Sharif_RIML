# Equal-cat score + Read

- Official BLIP-VQA Equal-cat mean: **0.818** (color 0.876 / shape 0.801 / texture 0.778)
- vs random **0.6135** / teacher ref **0.7427** → clears random numerically (also > teacher ref)
- Protocol: clear-feat BoN streams=12 N=32 — **not** joint ReNO teacher
- Noun-gate Read (stream0): bird **PASS**, volcano **SOFT**, tin **FAIL**, mouse **FAIL**, container **FAIL**
- `promotion_ready: false` until broader Read + 5k quota + protocol disclosure settled
