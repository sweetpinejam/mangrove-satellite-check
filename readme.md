Mangrove Forest Health Forecasting & Monitoring

A deep learning project for mangrove ecosystem health monitoring using Sentinel-2 satellite imagery and U-Net architectures, integrated with Google Earth Engine (GEE).

This repository contains an end-to-end pipeline that fetches multispectral satellite data, processes geographic pixel grids into tensors, and uses encoder–decoder models to predict and monitor forest health indicators.

📁 Dataset Access & External Storage

Note: Due to GitHub's individual file size limits (100MB), the large NumPy datasets used for training are hosted on Google Drive.

Download Data: [Google Drive Folder](https://drive.google.com/drive/folders/1mWem_HalCzSBtPrakftSsduoH7sD8t7m)

Setup: Download the .npy files and place them in a folder named data/ within the project root directory.

Overview

Monitoring mangrove health is vital for coastal biodiversity and carbon sequestration. This project automates the analysis of satellite data to provide high-resolution insights into forest conditions by transforming raw spectral data into actionable health intensity maps.

Key Technical Features:

Direct GEE Integration: Automated fetching of Sentinel-2 Surface Reflectance data.

Geospatial to Tensor Pipeline: Converts geographic coordinates and buffers into structured NumPy arrays and PyTorch tensors.

Skip-Connection Architecture: Preserves spatial resolution for precise pixel-level health forecasting.

Data Acquisition & Processing

1. Fetching (GEE API)

The project fetches Sentinel-2 data centered at specific coordinates (e.g., $101.714, 12.702$).

Filter: Cloud cover $< 10\%$ and specific temporal windows.

Spatial Buffer: A 500m buffer is applied around the point of interest.

Scale: Data is fetched at a 10m/pixel resolution.

2. Pixel Processing & Math

To prepare the data for the CNN, we perform a multi-step mathematical transformation:

Coordinate Alignment & Normalization
Satellite data is originally stored as Digital Numbers (DN). We convert these to Surface Reflectance (SR) values, typically ranging from $0$ to $10,000$.
Min-Max Scaling is applied to normalize the pixels to a $[0, 1]$ range:


$$x_{norm} = \frac{x - x_{min}}{x_{max} - x_{min}}$$

Handling "Extreme Case" Black Pixels
Black pixels ($0$ values) occur due to cloud masking or orbital paths. We use a Temporal Median Reduction over a 15–30 day window to filter these out:


$$Median(\{p_1, p_2, ... p_n\})$$


Remaining zero-value pixels are flagged in a binary mask $M \in \{0, 1\}^{H \times W}$, ensuring the loss function ignores invalid spectral data.

Strategic Padding
U-Net requires input dimensions divisible by $2^n$ (e.g., $128 \times 128$). We calculate symmetric padding:


$$padding_{top, bottom} = \lfloor \frac{128 - h}{2} \rfloor, \quad padding_{left, right} = \lfloor \frac{128 - w}{2} \rfloor$$


We use Reflective Padding at the edges to prevent the CNN from perceiving artificial "cliffs" at the boundary of the study area.

Model Architectures

1. The Encoder (Feature Extraction)

The contracting path captures spectral signatures through:

Convolution Blocks: Conv2D -> BatchNorm -> ReLU.

Dimensionality Reduction: 2x2 MaxPooling halves spatial resolution while doubling feature channels.

2. The Decoder (Spatial Reconstruction)

The expansive path reconstructs the spatial location of health changes:

Upsampling: Uses ConvTranspose2d to return the tensor to $128 \times 128$ dimensions.

Output Layer: A final $1 \times 1$ convolution maps features to a single-channel health intensity map.

3. Skip Connection Logic

The defining feature of this model is the bridge between encoder and decoder layers. The concatenation math:


$$X_{decoder\_input}^{(L)} = [Up(X_{decoder}^{(L+1)}), X_{encoder}^{(L)}]$$


This ensures that fine details (like narrow tidal channels or individual canopy gaps) are passed directly to reconstruction layers, keeping forest boundaries sharp.

Loss Function

A Masked L1/MSE Loss handles the unique challenges of satellite imagery. The loss is calculated only over valid pixels:


$$Loss = \frac{\sum |P_{pixel} - GT_{pixel}| \cdot Mask}{\sum Mask}$$

Training Pipeline

Optimizer: Adam (Learning rate: $1e-4$).

Scheduler: StepLR for convergence stability.

Data Loader: Custom MangroveDataset class handling .npy files and real-time augmentations (flips/rotations).

Running the Project

Requirements

pip install earthengine-api geemap torch torchvision numpy matplotlib tqdm


Authentication

import ee
ee.Authenticate()
ee.Initialize()


Execution
Run the notebook.ipynb notebook to fetch data, process pixel tensors, and train the model. Ensure the data/ folder contains the downloaded Google Drive files.