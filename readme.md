Mangrove Forest Health Forecasting & Monitoring

A deep learning project for mangrove ecosystem health monitoring using Sentinel-2 satellite imagery and U-Net architectures, integrated with Google Earth Engine (GEE).

This repository contains an end-to-end pipeline that fetches multispectral satellite data, processes geographic pixel grids into tensors, and uses encoder–decoder models to predict and monitor forest health indicators.

Overview

Monitoring mangrove health is vital for coastal biodiversity and carbon sequestration. This project automates the analysis of satellite data to provide high-resolution insights into forest conditions.

Key Technical Features:

Direct GEE Integration: Automated fetching of Sentinel-2 Surface Reflectance data.

Geospatial to Tensor Pipeline: Converts geographic coordinates and buffers into structured NumPy arrays and PyTorch tensors.

Skip-Connection Architecture: Preserves spatial resolution for precise pixel-level health forecasting.

Data Acquisition & Processing

Fetching (GEE API)

The project fetches Sentinel-2 data centered at specific coordinates (e.g., $101.714, 12.702$).

Filter: Cloud cover $< 10\%$ and specific temporal windows.

Spatial Buffer: A 500m buffer is applied around the point of interest.

Scale: Data is fetched at a 10m/pixel resolution.

Pixel Processing & Math

To prepare the data for the CNN, we perform a multi-step mathematical transformation:

1. Coordinate Alignment & Normalization

Satellite data is originally stored as Digital Numbers (DN). We convert these to Surface Reflectance (SR) values, typically ranging from $0$ to $10,000$.

Min-Max Scaling: We normalize the pixels to a $[0, 1]$ range:

$$x_{norm} = \frac{x - x_{min}}{x_{max} - x_{min}}$$

This ensures that high-reflectance areas (like sand) and low-reflectance areas (like water) are scaled consistently across different acquisition dates.

2. Handling "Extreme Case" Black Pixels

Black pixels ($0$ values) occur due to cloud masking or being outside the satellite's orbital path.

Temporal Median Reduction: Instead of one image, we use a collection over a 15–30 day window. The median operation ($median(\{p_1, p_2, ... p_n\})$) filters out transient "black" gaps or cloud shadows.

Masking: Any remaining zero-value pixels are flagged in a binary mask $M \in \{0, 1\}^{H \times W}$. This mask is passed to the loss function to ensure the model only learns from valid spectral data.

3. Strategic Padding

U-Net requires input dimensions divisible by $2^n$ (e.g., $128 \times 128$). Since geographic buffers rarely result in perfect pixel counts:

Pixel-wise Padding: We calculate the difference between the fetched grid $(h, w)$ and the required size $(128, 128)$.

Symmetric Pad:

$$padding_{top, bottom} = \lfloor \frac{128 - h}{2} \rfloor, \quad padding_{left, right} = \lfloor \frac{128 - w}{2} \rfloor$$

Edge Handling: We use Reflective Padding rather than Zero Padding at the edges of the mangrove forest to prevent the CNN from perceiving artificial "cliffs" at the boundary of the study area.

Model Architectures

The project utilizes a custom Encoder-Decoder U-Net designed specifically for dense spectral prediction. This architecture is chosen for its ability to combine global context with local pixel-level precision.

1. The Encoder (Feature Extraction)

The encoder acts as a contracting path that captures the "what" of the image (the spectral signatures of healthy vs. degraded mangroves).

Convolution Blocks: Each block consists of Conv2D -> BatchNorm -> ReLU. BatchNorm is critical here to handle the high variance in satellite spectral values.

Dimensionality Reduction: Using 2x2 MaxPooling, the model halves spatial resolution while doubling feature channels. This allows the model to "see" larger forest structures and landscape patterns.

2. The Decoder (Spatial Reconstruction)

The decoder is the expansive path that reconstructs the "where" (precise spatial location of health changes).

Upsampling: Uses ConvTranspose2d or MaxUnpooling to return the tensor to the original $128 \times 128$ dimensions.

Output Layer: A final $1 \times 1$ convolution maps the deep feature map to a single-channel health intensity map.

3. Skip Connection Logic

The defining feature of this model is the bridge between encoder and decoder layers.

The Concatenation Math:


$$X_{decoder\_input}^{(L)} = [Up(X_{decoder}^{(L+1)}), X_{encoder}^{(L)}]$$

Why it matters: In remote sensing, fine details (like narrow tidal channels or individual canopy gaps) are often lost during downsampling. Skip connections pass high-frequency spatial information directly to the reconstruction layers, ensuring that the boundaries of the mangrove forest remain sharp and accurately localized.

Loss Function

A Masked L1/MSE Loss is employed to handle the unique challenges of satellite imagery.

Since some pixels in a fetched tile might be "invalid" (e.g., water or no-data zones), the loss is calculated only over valid pixels:

$$Loss = \frac{\sum |P_{pixel} - GT_{pixel}| \cdot Mask}{\sum Mask}$$

This prevents "empty" edge pixels or non-mangrove areas from skewing the model's weights.

Training Pipeline

The training is handled via PyTorch with the following components:

Optimizer: Adam with a learning rate of $1e-4$. This adaptive optimizer is suited for the complex loss surfaces of multispectral data.

Scheduler: StepLR to reduce the learning rate as the model approaches a local minimum, preventing overshooting in the final stages of training.

Data Loader: A custom MangroveDataset class that reads .npy files and applies real-time augmentations (flips, rotations) to help the model generalize across different forest orientations.

Running the Project

1. Requirements

pip install earthengine-api geemap torch torchvision numpy matplotlib tqdm


2. Authentication

import ee
ee.Authenticate()
ee.Initialize()


3. Execution

Run the mangrove_monitor.ipynb notebook to fetch the data, process the pixel tensors, and train the health forecasting model.