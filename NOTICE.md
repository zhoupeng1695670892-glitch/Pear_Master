# Attribution and external dependencies

This repository contains the authors' local RGB representation, calibrated role evidence, boundary readout, sufficient-reference construction, localization objective and integration utilities for the accompanying manuscript.

The implementation builds on established operations including bilinear sampling, SVD and orthogonal projection, conditional ordinal probabilities, nonnegative readouts, sufficient-subset deletion, KL divergence, EMA and DIoU. Research attribution is given in the accompanying manuscript. In particular, conditional grade probabilities follow Shi, Cao and Raschka (2023), and the geometric box objective follows Zheng et al. (2020).

The original code distributed here is covered by LICENSE. PyTorch, optional YOLO-Master/Ultralytics integrations, the image-text extension, text encoders, pretrained weights and datasets are external dependencies with their own terms. Their source, model files and assets are not included or relicensed by this package.
