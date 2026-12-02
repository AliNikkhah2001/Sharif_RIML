# Kaggle export mount path (2026-11-23)

Probe notebook `alinikkhah2001/mapper-export-mount-probe` showed datasets mount at:

`/kaggle/input/datasets/<owner>/<slug>/`

not the classic `/kaggle/input/<slug>/`.

Mapper export builder now (1) accepts the nested mount and (2) searches `/kaggle/input` for `manifest.json` / unpacks zip archives if needed.
