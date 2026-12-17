# High-Fidelity Image Restoration

A NumPy study of grayscale image restoration from incomplete pixel measurements. This is a new implementation inspired by an IIT Gandhinagar project on image reconstruction.

## Run the experiment

Use Python 3.10 or newer.

```sh
python -m pip install -r requirements.txt
python demo.py --missing 0.5 --output output
```

The demo writes a reference image, a masked image, and three reconstructions as grayscale PGM files. The printed PSNR is computed only on the held-out pixels.

## Method

A low-rank factorization estimates the image after subtracting the mean of its observed pixels. Both solvers minimize the same regularized squared error over the same observed mask. Alternating least squares fits each factor through ridge regression. Alternating gradient steps update the factors using a step size based on their spectral norms. Both preserve the known pixels and are compared with mean fill.

The synthetic scene has strong low-rank structure. PSNR from this experiment describes performance on that scene and mask. Natural images, large contiguous holes, and textured scenes may need patch-based methods or additional priors.
