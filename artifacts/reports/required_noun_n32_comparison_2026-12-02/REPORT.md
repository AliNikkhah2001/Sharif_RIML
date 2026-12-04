# Required-noun N=32 comparison

**Not** Equal-cat. Mean BLIP-rr Δ **+0.540**.

![plot](figures/required_noun_n32_blip_products.png)

## bird (`color_val:136`)

*a brown bird and a blue bear*

| method | BLIP product |
|---|---:|
| identity | 0.000 |
| noun-min | 0.125 |
| BLIP-rr | **0.868** |
| Δ rr−id | **+0.868** |

![grid](samples/bird_n32_grid.png)

## tin (`shape_val:83`)

*a round cookie and a square tin*

| method | BLIP product |
|---|---:|
| identity | 0.423 |
| noun-min | 0.862 |
| BLIP-rr | **0.930** |
| Δ rr−id | **+0.507** |

![grid](samples/tin_n32_grid.png)

## volcano (`shape_val:181`)

*a pyramidal mountain and a conical volcano*

| method | BLIP product |
|---|---:|
| identity | 0.302 |
| noun-min | 0.609 |
| BLIP-rr | **0.655** |
| Δ rr−id | **+0.353** |

![grid](samples/volcano_n32_grid.png)

## wallet (`texture_val:15`)

*a leather wallet and a glass window*

| method | BLIP product |
|---|---:|
| identity | 0.341 |
| noun-min | 0.741 |
| BLIP-rr | **0.775** |
| Δ rr−id | **+0.434** |

![grid](samples/wallet_n32_grid.png)

## Read caveats

- bird: clear blue bear + brown birds
- tin: clear square tin
- volcano: metric↑; peaks still mostly pyramidal — fail closed visually
- wallet: possible ID-window gaming
