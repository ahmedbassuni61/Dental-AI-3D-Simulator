_base_ = './dinov3_vitb16loranewtrain19.py'

model = dict(
    backbone=dict(
        pretrained='/data/tangkun/project/DEIMv2/ckpts/dinov3_vitb16_pretrain_lvd1689m-73cec8be.pth',
        lora=dict(r=16)))

work_dir = './work_dirs/alphadent/dinov3_vitb16_lora_official_rank16'

