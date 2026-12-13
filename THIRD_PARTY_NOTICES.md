# Third-party material in negconv

The published package contains the following work by others. Libraries that are installed
alongside it (NumPy, rawpy/LibRaw, tifffile, OpenCV, Pillow, ONNX Runtime, certifi) are
separate packages with their own licences.

## Inter typeface

`negconv/fonts/Inter.ttf`, used on the contact sheet. SIL Open Font License 1.1;
the full text is in `negconv/fonts/Inter-OFL.txt`.
Source: <https://github.com/rsms/inter>

## Not included: image orientation model

`--auto-rotate` downloads this model on first use; it is not part of the package.
Deep image orientation detection by Duarte Barbosa, MIT licence, fine-tuned from
torchvision's EfficientNetV2-S (BSD 3-Clause).
Source: <https://huggingface.co/DuarteBarbosa/deep-image-orientation-detection>
