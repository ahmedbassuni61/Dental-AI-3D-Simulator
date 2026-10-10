import json

for path in ['dinodent_kaggle_iop_compass.ipynb', 'dinodent.ipynb']:
    with open(path, 'r', encoding='utf-8') as f:
        nb = json.load(f)
    for cell in nb['cells']:
        src = ''.join(cell.get('source', []))
        if '!pip install -q ultralytics' in src and 'huggingface_hub' not in src:
            cell['source'] = [s.replace('pyyaml', 'pyyaml huggingface_hub pandas') for s in cell['source']]
        if 'model = YOLO(\'yolo26m.pt\')' in src:
            cell['source'] = [
                'from ultralytics import YOLO\n',
                'from dinodental.utils import HuggingFaceSync\n',
                '\n',
                '# Load YOLO26 Medium backbone (native STAL & NMS-free head)\n',
                'model = YOLO(\'yolo26m.pt\')\n',
                '\n',
                'dataset_yaml = str(YOLO_DIR / \'data.yaml\') if (YOLO_DIR / \'data.yaml\').exists() else \'configs/yolo_unified_32class.yaml\'\n',
                '\n',
                'PROJECT_DIR = \'/kaggle/working/work_dirs\'\n',
                'RUN_NAME = \'yolo26m_teeth_fdi_full_cohort\'\n',
                'RUN_DIR = f\"{PROJECT_DIR}/{RUN_NAME}\"\n',
                '\n',
                '# Auto-sync best checkpoint to Hugging Face when mAP50 improves\n',
                'hf_sync = HuggingFaceSync(\n',
                '    run_dir=RUN_DIR,\n',
                '    repo_id=\'ahmedbassuni61/DinoDental\',\n',
                '    secret_key=\'Hugging_face\',\n',
                ')\n',
                'hf_sync.start_watcher(poll_interval=10.0)\n',
                '\n',
                'try:\n',
                '    results = model.train(\n',
                '        data=dataset_yaml,\n',
                '        epochs=100,\n',
                '        patience=25,\n',
                '        imgsz=640,\n',
                '        batch=64,\n',
                '        device=[0, 1],\n',
                '        workers=4,\n',
                '        project=PROJECT_DIR,\n',
                '        name=RUN_NAME,\n',
                '        save=True,\n',
                '        save_period=10,\n',
                '    )\n',
                'finally:\n',
                '    hf_sync.stop_watcher()\n',
                '\n',
                'print(f\'✅ Best model checkpoint saved to: {results.save_dir}\')\n',
                'print(f\'🤗 Hugging Face Repository: https://huggingface.co/{hf_sync.repo_id}\')\n'
            ]
    with open(path, 'w', encoding='utf-8') as f:
        json.dump(nb, f, indent=1)
    print(f'Successfully updated {path}')
