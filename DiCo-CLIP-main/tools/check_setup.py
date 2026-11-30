"""Check DiCo-CLIP source, Python imports and dataset/weight paths."""
import argparse
import ast
import importlib
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--imports", action="store_true", help="Import the model and entry points")
    parser.add_argument("--assets", action="store_true", help="Check dataset lists and pretrained weights")
    parser.add_argument("--config", type=Path,
                        default=ROOT / "config/pascal/pascal_split0_resnet50_dico_clip.yaml")
    cli = parser.parse_args()
    os.chdir(ROOT)
    errors = []
    source_files = [p for folder in [ROOT, ROOT / "model", ROOT / "util", ROOT / "clip",
                                    ROOT / "tools", ROOT / "pytorch_grad_cam",
                                    ROOT / "pytorch_grad_cam/utils"] for p in folder.glob("*.py")]
    for path in source_files:
        try:
            compile(path.read_text(encoding="utf-8-sig"), str(path), "exec")
        except Exception as exc:
            errors.append(f"Source {path.relative_to(ROOT)}: {exc}")
    print(f"Checked {len(source_files)} Python source files")
    if cli.imports:
        # NumPy must initialize MKL before importing PyTorch in Conda environments.
        for name in ["numpy", "model.DiCo_CLIP", "model.get_cam", "train", "test", "util.dataset"]:
            try:
                importlib.import_module(name)
                print("Import OK:", name)
            except Exception as exc:
                errors.append(f"Import {name}: {type(exc).__name__}: {exc}")
    if cli.assets:
        from util.config import load_cfg_from_cfg_file
        from util.dataset import resolve_data_path
        config = load_cfg_from_cfg_file(str(cli.config.resolve()))
        resources = [Path(config.data_root), Path(config.annotation_root), Path(config.clip_path),
                     Path("initmodel/resnet50_v2.pth"),
                     Path(f"initmodel/PSPNet/{config.data_set}/split{config.split}/resnet{config.layers}/best.pth")]
        for mode in ["train", "val"]:
            folder = Path("lists") / config.data_set / "fss_list" / mode
            data_file = folder / f"data_list_{config.split}.txt"
            pool_file = folder / f"sub_class_file_list_{config.split}.txt"
            resources += [data_file, pool_file, Path(config.base_data_root) / mode / str(config.split)]
            if data_file.is_file():
                for line in data_file.read_text().splitlines()[:3]:
                    for value in line.split():
                        resources.append(Path(resolve_data_path(value, config.data_root)))
            if pool_file.is_file():
                pools = ast.literal_eval(pool_file.read_text())
                if not pools or any(not entries for entries in pools.values()):
                    errors.append(f"An empty support pool was found in {pool_file}")
        for path in resources:
            if not path.exists():
                errors.append(f"Missing resource: {path}")
        if not errors:
            print("Dataset and pretrained-weight paths are available")
    for error in errors:
        print("ERROR:", error)
    if errors:
        return 1
    print("All requested checks passed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
