_base_ = './dinov3_vitb16lora.py'

model = dict(backbone=dict(lora=dict(r=16)))

work_dir = './work_dirs/oxrays/dinov3_vitb16_lora_official_rank16'
