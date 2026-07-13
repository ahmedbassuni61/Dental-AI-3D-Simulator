from mmseg.registry import DATASETS
from .basesegdataset import BaseSegDataset


@DATASETS.register_module()
class DentalPeriodontitisDataset(BaseSegDataset):
    """Impacted teeth 二分类语义分割数据集.

    目录结构要求：
        data_root/
            img_dir/
                train/*.png
                val/*.png
            ann_dir/
                train/*.png
                val/*.png

    mask 像素值：0=背景, 1=Impacted_teeth
    """

    METAINFO = dict(
        classes=('background', 'Periodontitis'),
        palette=[[0, 0, 0], [255, 255, 255]]
    )

    def __init__(self,
                 img_suffix='.png',
                 seg_map_suffix='.png',
                 reduce_zero_label=False,
                 **kwargs):
        super().__init__(
            img_suffix=img_suffix,
            seg_map_suffix=seg_map_suffix,
            reduce_zero_label=reduce_zero_label,
            **kwargs)
