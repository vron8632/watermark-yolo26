"""Create symlinks to existing datasets for GitHub reproducibility"""
import os, sys

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'data')
os.makedirs(DATA_DIR, exist_ok=True)

links = {
    'coco': '/media/oyp/数据/Projects/042_image_forensic/DuetGuard/data/coco',
    'aigc_test': '/media/oyp/数据/Projects/042_image_forensic/DuetGuard/data/aigc_test',
    'casia2': '/media/oyp/数据/Projects/042_image_forensic/DuetGuard/data/casia2',
    'columbia': '/media/oyp/数据/Projects/042_image_forensic/DuetGuard/data/columbia',
}

for name, target in links.items():
    link_path = os.path.join(DATA_DIR, name)
    if os.path.exists(link_path):
        print(f'✅ {name} already linked')
    elif os.path.exists(target):
        os.symlink(target, link_path)
        print(f'✅ Linked {name} → {target}')
    else:
        print(f'⚠️  Source not found: {target}')
