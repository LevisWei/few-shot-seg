"""Build portable FSS lists and base-class masks using the existing protocol."""
import argparse
import ast
import os
from pathlib import Path
import sys
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def relative_pair(pair, data_root):
    return tuple(os.path.relpath(Path(value).resolve(), data_root) for value in pair)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, choices=["pascal", "coco"])
    parser.add_argument("--fold", nargs="+", type=int, choices=range(4), default=[0, 1, 2, 3])
    parser.add_argument("--config", type=Path, help="Optional dataset/path overrides from a release YAML")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--base-data-root", type=Path)
    parser.add_argument("--train-list", type=Path)
    parser.add_argument("--val-list", type=Path)
    parser.add_argument("--lists-root", type=Path, default=ROOT / "lists")
    parser.add_argument("--use-split-coco", action=argparse.BooleanOptionalAction, default=None)
    parser.add_argument("--skip-fss", action="store_true", help="Generate base masks from existing FSS lists")
    parser.add_argument("--skip-base", action="store_true", help="Only generate FSS lists")
    parser.add_argument("--overwrite", action="store_true", help="Replace existing generated outputs")
    cli = parser.parse_args()

    import cv2
    import numpy as np
    from tqdm import tqdm
    from util.config import load_cfg_from_cfg_file
    from util.dataset import make_dataset, resolve_data_path
    from util.util import get_train_val_set

    config_path = cli.config or ROOT / f"config/{cli.dataset}/{cli.dataset}_split0_resnet50_dico_clip.yaml"
    config = load_cfg_from_cfg_file(str(config_path.resolve()))
    if config.data_set != cli.dataset:
        parser.error("--dataset and --config refer to different datasets")

    def rooted(value):
        value = Path(value).expanduser()
        return value.resolve() if value.is_absolute() else (ROOT / value).resolve()

    data_root = rooted(cli.data_root or config.data_root)
    base_root = rooted(cli.base_data_root or config.base_data_root)
    lists_root = rooted(cli.lists_root)
    master_lists = {"train": rooted(cli.train_list or config.train_list),
                    "val": rooted(cli.val_list or config.val_list)}
    use_split_coco = config.use_split_coco if cli.use_split_coco is None else cli.use_split_coco

    for fold in cli.fold:
        args = SimpleNamespace(data_set=cli.dataset, split=fold, use_split_coco=use_split_coco)
        base_classes, novel_classes = get_train_val_set(args)
        for mode, classes in [("train", base_classes), ("val", novel_classes)]:
            folder = lists_root / cli.dataset / "fss_list" / mode
            data_file = folder / f"data_list_{fold}.txt"
            pool_file = folder / f"sub_class_file_list_{fold}.txt"
            if not cli.skip_fss:
                if data_file.exists() != pool_file.exists() and not cli.overwrite:
                    raise FileExistsError(f"Incomplete FSS list pair in {folder}; use --overwrite to rebuild")
                if (data_file.exists() or pool_file.exists()) and not cli.overwrite:
                    print(f"Keeping existing FSS lists: {cli.dataset} fold{fold} {mode}")
                else:
                    if not master_lists[mode].is_file():
                        raise FileNotFoundError(f"Download the standard image list first: {master_lists[mode]}")
                    pairs, pools = make_dataset(
                        split=fold, data_root=str(data_root), data_list=str(master_lists[mode]),
                        sub_list=classes, filter_intersection=(mode == "train"),
                    )
                    if not pairs or any(not pools[category] for category in classes):
                        raise ValueError(f"Empty data/support pool: {cli.dataset} fold{fold} {mode}")
                    folder.mkdir(parents=True, exist_ok=True)
                    relative = [relative_pair(pair, data_root) for pair in pairs]
                    data_file.write_text("".join(f"{image} {mask}\n" for image, mask in relative))
                    relative_pools = {category: [relative_pair(pair, data_root) for pair in entries]
                                      for category, entries in pools.items()}
                    pool_file.write_text(repr(relative_pools))
                    print(f"Saved {len(pairs)} query images to {data_file}")
            if cli.skip_base:
                continue
            if not data_file.is_file() or not pool_file.is_file():
                raise FileNotFoundError(f"Generate FSS lists first: {data_file}")
            pools = ast.literal_eval(pool_file.read_text())
            if set(pools) != set(classes):
                raise ValueError(f"FSS class split does not match the selected configuration: {pool_file}")
            lookup = np.zeros(256, dtype=np.uint8)
            lookup[255] = 255
            for index, category in enumerate(base_classes, start=1):
                lookup[category] = index
            destination = base_root / mode / str(fold)
            destination.mkdir(parents=True, exist_ok=True)
            for line in tqdm(data_file.read_text().splitlines(), desc=f"base masks: fold{fold} {mode}"):
                _, stored_mask = line.split()
                mask_path = Path(resolve_data_path(stored_mask, str(data_root)))
                output = destination / mask_path.name
                if output.is_file() and not cli.overwrite:
                    continue
                mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
                if mask is None:
                    raise FileNotFoundError(f"Cannot read semantic annotation: {mask_path}")
                if not cv2.imwrite(str(output), lookup[mask]):
                    raise OSError(f"Cannot write base annotation: {output}")
            print(f"Base annotations ready: {destination}")


if __name__ == "__main__":
    main()
