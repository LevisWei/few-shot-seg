# Standard dataset indices

These four text files are derived from the official [PFENet repository](https://github.com/JIA-Lab-research/PFENet), pinned to commit `a5056754d232829644e84d36b1e1d30818bd4c4f`.

| Included file | Entries | Upstream source |
|---|---:|---|
| `pascal/voc_sbd_merge_noduplicate.txt` | 5,953 | [voc_sbd_merge_noduplicate.txt](https://github.com/JIA-Lab-research/PFENet/blob/a5056754d232829644e84d36b1e1d30818bd4c4f/lists/pascal/voc_sbd_merge_noduplicate.txt) |
| `pascal/val.txt` | 1,449 | [val.txt](https://github.com/JIA-Lab-research/PFENet/blob/a5056754d232829644e84d36b1e1d30818bd4c4f/lists/pascal/val.txt) |
| `coco/train.txt` | 82,081 | [train_data_list.txt](https://github.com/JIA-Lab-research/PFENet/blob/a5056754d232829644e84d36b1e1d30818bd4c4f/lists/coco/train_data_list.txt) |
| `coco/val.txt` | 40,137 | [val_data_list.txt](https://github.com/JIA-Lab-research/PFENet/blob/a5056754d232829644e84d36b1e1d30818bd4c4f/lists/coco/val_data_list.txt) |

Each row contains an image path followed by a semantic-mask path. Samples, filenames, and row order are unchanged. The PASCAL paths retain their upstream `JPEGImages/` and `SegmentationClassAug/` layout. The machine-specific COCO prefixes are replaced with portable paths matching this repository:

```text
train2014/COCO_train2014_<id>.jpg annotations/train2014/COCO_train2014_<id>.png
val2014/COCO_val2014_<id>.jpg annotations/val2014/COCO_val2014_<id>.png
```

Paths are resolved relative to the corresponding YAML `data_root`. Prepare the semantic PNGs in the directories documented in the main README. These files contain indices only, not images or annotations.

Run `tools/prepare_data.py` to generate fold-specific FSS lists and base annotations. Generated `fss_list/` directories are excluded by `.gitignore`; the four standard indices are included in the source release.
