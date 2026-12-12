# TS-Hadamard-CS

**Block-Based Compressive Image Acquisition Using a 2D Total Sequency (TS)-Ordered Hadamard Matrix**

**Manuscript:** _Fast Real-Time Image Reconstruction via 2D Hadamard
Total Sequency Ordering in Compressive Sensing_

**Authors:** Dr. Mohammad Amiri, Alireza Ghafari

## Overview

This repository provides the implementation of a block-based compressive image acquisition method using a Hadamard measurement matrix reordered according to a two-dimensional Total Sequency (TS) metric.

The method evaluates image reconstruction quality and computational time using PSNR, SSIM, and processing-time measurements.

## Method

The main steps are:

1. Generate a Hadamard matrix of size N × N, where N = b² and b is the block size.
2. Reshape each Hadamard row into a 2D array using the nearest factors of N.
3. Calculate the horizontal and vertical sign changes and add them to obtain the Total Sequency (TS) value.
4. Sort the Hadamard rows in ascending order of their TS values. The original row index is used as a tie-breaker.
5. Select the first M rows according to the sampling ratio:

   `M = round(N × MR)`

6. Compute the Moore–Penrose pseudoinverse of the resulting measurement matrix.
7. Divide each image into non-overlapping blocks, acquire measurements, and reconstruct each block using the precomputed pseudoinverse.

The reconstruction is performed directly using the pseudoinverse. The implementation does not use iterative sparse recovery algorithms or require model training.

Both grayscale and RGB images are supported. For RGB images, the three color channels are processed independently.

## Requirements

Install the required Python packages:

```bash
pip install numpy scipy scikit-image Pillow pandas tqdm
```

## Usage

The main experiment parameters are defined near the end of the Python script:

```python
MR = 0.04
block_size = 32
```

To run the experiment, set the input and output directories in the script:

```python
input_folder = 'data/set11'
output_folder = 'results/'
```

Place the input images in the specified input directory and execute the Python script.

The block size should be a suitable power of two for Hadamard matrix generation.

## Output

Each execution creates a new timestamped directory under `results/`, containing:

- **images/**: Reconstructed images saved in PNG format.
- **CSV file**: Per-image and average quality and computational-time results.

The CSV file includes:

- Image filename
- Dataset name
- Block size
- Hadamard matrix dimension (\(N\))
- Sampling ratio (MR)
- Number of measurements
- Hadamard generation time
- TS reordering time
- Pseudoinverse computation time
- SSIM
- PSNR (dB)
- Image reconstruction time
- Total online processing time

An additional row reports the average SSIM, PSNR, reconstruction time, and online processing time across the processed images.

## Computational-Time Definitions

The implementation reports three categories of computational time:

**Offline preprocessing time**

- Hadamard matrix generation
- TS-based row reordering
- Pseudoinverse computation

These operations are performed once per execution and their times are recorded separately.

**Image Reconstruction Time**

This measures the time required to reconstruct all image blocks using the precomputed Moore–Penrose pseudoinverse. For RGB images, the reconstruction times of the three channels are accumulated.

**Total Online Processing Time**

This includes:

- Image block partitioning and border padding
- Measurement acquisition
- Block reconstruction
- Reassembly of reconstructed blocks into the full image

It excludes offline preprocessing, including Hadamard generation, TS reordering, and pseudoinverse computation.

## Implementation Details

- The full Hadamard matrix and its reordered version are stored using `int8`.
- The compressed measurement matrix is converted to `float64` for numerical computations.
- The pseudoinverse is computed once and reused for all image blocks and images in the execution.
- Images whose dimensions are not exact multiples of the block size are zero-padded at the borders. Reconstructed images are cropped to their original dimensions.
- Reconstructed pixel values are clipped to the range [0, 1] before quality evaluation and saving.
- For grayscale images, PSNR and SSIM are calculated directly.
- For RGB images, PSNR and SSIM are calculated separately for each channel, and the three channel values are averaged to obtain the image-level metrics.

## Reference Results

The following values are reference PSNR results reported in the manuscript for the proposed method.

**Set11 (grayscale images)**

| Sampling Ratio | PSNR (dB) |
| -------------: | --------: |
|           0.01 |     19.61 |
|           0.04 |     22.21 |
|           0.10 |     24.38 |
|           0.25 |     27.68 |

**Urban100 (HR images)**

| Sampling Ratio | PSNR (dB) |
| -------------: | --------: |
|           0.01 |     18.25 |
|           0.04 |     20.35 |

Here, HR refers to the original high-resolution Urban100 images.

## License

Please refer to the repository's license information for terms of use.
