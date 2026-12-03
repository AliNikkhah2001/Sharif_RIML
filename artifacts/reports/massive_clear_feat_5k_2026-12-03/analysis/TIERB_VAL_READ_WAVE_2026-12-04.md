# Tier-B val Read wave 2026-12-04

Unaudited val majors with images: **92** (of 130 major_val). This wave audited **8** top-Δ rows.

| prompt_id | Δ | verdict | note |
|-----------|--:|---------|------|
| color_val:282 | 0.814 | FAIL-CLOSED | no green vintage car |
| color_val:156 | 0.766 | SOFT-PASS | blue pen + yellow highlighter (blur) |
| color_val:121 | 0.753 | PASS | blue boat + red books |
| color_val:122 | 0.740 | FAIL-CLOSED | red boats; no blue book |
| color_val:133 | 0.709 | SOFT-PASS | red vase; yellow book soft |
| texture_val:34 | 0.694 | PASS | plastic + fabric |
| texture_val:43 | 0.674 | PASS | plastic + leather chair |
| color_val:14 | 0.649 | PASS | green banana + brown dog |

Wave PASS+SOFT: **6/8**. Cumulative audits n=138, PASS+SOFT=91. Val audits n=47 PASS+SOFT=33.

`not_equal_cat_blip`. Does **not** clear 0.6135.

## Wave 2 (+8)

| id | Δ | verdict |
|----|--:|--------|
| color_val:235 |  | FAIL-CLOSED |
| texture_val:22 |  | SOFT-PASS |
| color_val:68 |  | FAIL-CLOSED |
| color_val:80 |  | FAIL-CLOSED |
| color_val:289 |  | PASS |
| color_val:179 |  | FAIL-CLOSED |
| shape_val:51 |  | FAIL-CLOSED |
| shape_val:73 |  | SOFT-PASS |

Cumulative unique audits=146 PASS+SOFT=94; val {'n': 55, 'verdicts': {'PASS': 20, 'SOFT-PASS': 16, 'FAIL-CLOSED': 19}, 'pass_soft': 36}.
