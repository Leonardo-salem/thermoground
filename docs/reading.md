# Reading

## Loader (thermoground/data.py)
The benchmark ships one torch-pickled list per split and per condition (illumination, size, occlusion, scene, weather). Each entry is an image file name shared by the rgb/ and ir/ folders, the image size, an x, y, w, h box, the expression, and integer condition codes. The loader turns entries into dicts with x1, y1, x2, y2 boxes and a light label; test instances also record which of the test/testA/testB/testC files contain them.
- RGBT-GroundBench paper, Sec. 3.3: https://arxiv.org/abs/2512.24561
- Reference loader: https://github.com/crazyxiaoxi/RGBT-GroundBench/blob/main/datasets/data_loader.py (TransVGDataset.pull_item)
