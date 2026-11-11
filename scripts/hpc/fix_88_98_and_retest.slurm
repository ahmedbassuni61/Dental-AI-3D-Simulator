#!/bin/bash
#SBATCH --job-name=fix_retest
#SBATCH --partition=main
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=5
#SBATCH --mem=32G
#SBATCH --time=00:35:00
#SBATCH --output=logs/fix_retest_%j.out
#SBATCH --error=logs/fix_retest_%j.err

set -e
mkdir -p logs runs/train_scratch runs/mobilesam_eval

if [ -f "/nfs/slurm/conda/etc/profile.d/conda.sh" ]; then
    source "/nfs/slurm/conda/etc/profile.d/conda.sh"
elif [ -f "$HOME/miniconda3/etc/profile.d/conda.sh" ]; then
    source "$HOME/miniconda3/etc/profile.d/conda.sh"
elif [ -f "$HOME/anaconda3/etc/profile.d/conda.sh" ]; then
    source "$HOME/anaconda3/etc/profile.d/conda.sh"
else
    eval "$(conda shell.bash hook 2>/dev/null)" || true
fi

export PATH="$HOME/envs/dinodental/bin:$PATH"
export PYTHONNOUSERSITE=1

cd "$HOME/DinoDental"

echo "================================================================================="
echo "   FIXING SWAPPED IOP_Upper <-> IOP_Down (JSON + PNG) FOR PATIENTS 88 & 98"
echo "   AND RE-RUNNING NATIVE 1024 TEST EVALUATION (LOWER & UPPER)"
echo "================================================================================="

echo ">>> [1/4] Swapping IOP_Upper <-> IOP_Down for Patients 88 and 98 & Refreshing YOLO Test Labels..."
python -c "
import json
import sys
from pathlib import Path

sys.path.insert(0, 'src')
from dinodental.data.adapter import discover_patient, parse_annotation
from dinodental.data.converter_yolo import VIEW_FDI_TO_CLASS, export_image_to_yolo

raw_root = Path('/scratch/alexgp008/IOP-Compass')
yolo_root = Path('/scratch/alexgp008/yolo_views')

for pid in ['88', '98']:
    pdir = raw_root / f'Patient_{pid}'
    up_json = pdir / f'IOP_Upper_{pid}.json'
    dn_json = pdir / f'IOP_Down_{pid}.json'
    up_png = pdir / f'IOP_Upper_{pid}.png'
    dn_png = pdir / f'IOP_Down_{pid}.png'

    _, _, up_insts = parse_annotation(up_json)
    _, _, dn_insts = parse_annotation(dn_json)
    up_fdis = [i.fdi for i in up_insts if i.fdi]
    dn_fdis = [i.fdi for i in dn_insts if i.fdi]

    up_has_lower = any(f // 10 in (3, 4) for f in up_fdis)
    dn_has_upper = any(f // 10 in (1, 2) for f in dn_fdis)

    if up_has_lower and dn_has_upper:
        for src_a, src_b in [(up_json, dn_json), (up_png, dn_png)]:
            tmp = src_a.with_suffix('.swap_tmp' + src_a.suffix)
            src_a.rename(tmp)
            src_b.rename(src_a)
            tmp.rename(src_b)

        # Update imagePath field inside JSONs if present
        for jf, img_name in [(up_json, up_png.name), (dn_json, dn_png.name)]:
            payload = json.loads(jf.read_text(encoding='utf-8'))
            if 'imagePath' in payload:
                payload['imagePath'] = img_name
                jf.write_text(json.dumps(payload, indent=2), encoding='utf-8')
        print(f'[+] Swapped Patient_{pid}: IOP_Upper_{pid}.{{png,json}} <-> IOP_Down_{pid}.{{png,json}}')
    else:
        print(f'[=] Patient_{pid} already canonical (up_fdis={up_fdis[:3]}, dn_fdis={dn_fdis[:3]})')

    rec = discover_patient(pdir)
    for view_key, img_rec in [('upper', rec.images.get('upper_occlusal')), ('lower', rec.images.get('lower_occlusal'))]:
        if img_rec:
            ok = export_image_to_yolo(
                img_rec,
                images_dir=yolo_root / view_key / 'images' / 'test',
                labels_dir=yolo_root / view_key / 'labels' / 'test',
                is_segmentation=False,
                mirror_horizontal=False,
                fdi_map=VIEW_FDI_TO_CLASS[view_key],
            )
            print(f'    Re-exported P{pid} [{view_key}] YOLO test label: {ok} (n_inst={len(img_rec.instances)})')

for view_key in ['lower', 'upper']:
    cache_f = yolo_root / view_key / 'labels' / 'test.cache'
    if cache_f.exists():
        cache_f.unlink()
        print(f'[+] Cleared stale YOLO test cache: {cache_f}')
"

echo ""
echo ">>> [2/4] Re-evaluating Standalone YOLO26m (1024, split='test') on Lower & Upper..."
python -c "
import json
from pathlib import Path
from ultralytics import YOLO

for view, nc in [('lower', 16), ('upper', 16)]:
    w = Path(f'runs/train_scratch/{view}/best.pt')
    d = Path(f'/scratch/alexgp008/yolo_views/{view}/data.yaml')
    print(f'\n--- YOLO-Only Hold-out Test Eval [{view.upper()}] at imgsz=1024 ---')
    m = YOLO(str(w)).val(data=str(d), split='test', imgsz=1024, batch=8, device=0, half=True, plots=False, verbose=True)
    rd = m.results_dict
    mp = float(rd.get('metrics/precision(B)', 0.0))
    mr = float(rd.get('metrics/recall(B)', 0.0))
    map50 = float(rd.get('metrics/mAP50(B)', 0.0))
    map50_95 = float(rd.get('metrics/mAP50-95(B)', 0.0))
    fitness = float(rd.get('fitness', 0.1 * map50 + 0.9 * map50_95))
    out = {
        'Model': 'YOLO26m', 'View': view.upper(), 'Classes': nc, 'Imgsz': 1024,
        'Precision': mp, 'Recall': mr, 'mAP50': map50, 'mAP50_95': map50_95, 'Fitness': fitness,
        'WisdomBoost': True, 'WisdomWeight': 2.5, 'FocalGamma': 1.5,
    }
    jf = Path(f'runs/train_scratch/{view}/yolo_test_metrics.json')
    jf.write_text(json.dumps(out, indent=2), encoding='utf-8')
    print(f'[+] Updated 1024 YOLO test metrics {jf}: P={mp:.4f}, R={mr:.4f}, mAP50={map50:.4f}, mAP50-95={map50_95:.4f}')
"

echo ""
echo ">>> [3/4] Re-evaluating MobileSAM DSC at Native 1024 (RAW vs POST-PROC vs PAPER) on Lower & Upper..."
python tools/evaluate_mobilesam_dsc.py \
    --views lower upper \
    --weights-dir runs/train_scratch \
    --imgsz 1024 \
    --compare-postproc \
    --device 0

echo ""
echo ">>> [4/4] Generating Updated Consolidated Comparison Report..."
python tools/generate_final_comparison.py

echo "[+] Dataset Fix & Re-evaluation Complete!"
