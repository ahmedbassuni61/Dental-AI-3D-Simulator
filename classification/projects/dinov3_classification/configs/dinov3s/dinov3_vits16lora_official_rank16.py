_base_ = './dinov3_vits16lora.py'

model = dict(backbone=dict(lora=dict(r=16)))

work_dir = './work_dirs/MTMD/dinov3_vits16_lora_official_rank16'
