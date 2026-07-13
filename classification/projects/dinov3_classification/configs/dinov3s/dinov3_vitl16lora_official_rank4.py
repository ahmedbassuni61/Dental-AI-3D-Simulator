_base_ = './dinov3_vitl16lora.py'

model = dict(backbone=dict(lora=dict(r=4)))

work_dir = './work_dirs/MTMD/dinov3_vitl16_lora_official_rank4'
