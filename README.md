# Image Similarity and Emoji Mosaics

This collection of Python experiments uses visual similarity to replace regions of a photo with small images. The mosaic script reads `img1.jpg` and writes `output.jpg`.

## How a mosaic is built

1. [main.py](main.py) resizes images to 224 × 224 pixels and extracts vectors from the `fc2` layer of VGG16.
2. [pincone.py](pincone.py) handles vector storage and lookup in Pinecone.
3. [build.py](build.py) matches a tile to a candidate emoji.
4. [final.py](final.py) resizes the chosen image to fit the tile and writes the assembled result.

## Preparing a small experiment

Use an isolated Python environment with OpenCV, NumPy, Keras, Pillow, PyYAML, and a Pinecone client compatible with the calls in the scripts. Review the paths in `build.py` and the local `config.yaml` settings expected by `pincone.py`. Keep credentials outside Git.

Index a few candidate images first. Check that a query for one of those images returns an ID that resolves to a readable local file. Then try a small input photo. A missing candidate file can interrupt assembly even when the vector search succeeds.

[similar.py](similar.py) explores similarity with locally saved feature vectors. The similarly named `Pinecone.py` and `pincone.py` are distinct files.

## Compare tile sizes

For a quick comparison, run the same photo with two different tile sizes. Smaller tiles preserve more detail but require more lookups. Compare a high-contrast edge and a flat background separately to see whether the change helps.

---

**Topics** · [python](https://github.com/topics/python) · [computer-vision](https://github.com/topics/computer-vision) · [vgg16](https://github.com/topics/vgg16) · [opencv](https://github.com/topics/opencv) · [pinecone](https://github.com/topics/pinecone) · [image-similarity](https://github.com/topics/image-similarity)
