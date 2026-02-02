# PyTorch CNN Architecture Experimentation on Mini-ImageNet with Model Interpretability

[![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.9.0-orange.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

## 📋 Summary

This project presents a comprehensive deep learning study focused on **Convolutional Neural Network (CNN) architecture experimentation** and **model interpretability** using the Mini-ImageNet dataset. The work is divided into two main parts:

- **Part A**: Systematic experimentation with 6 different CNN architectures to understand the impact of various design choices (convolutional layers, fully connected layers, pooling strategies, dropout) on classification performance.

- **Part B**: Model interpretability analysis using **occlusion sensitivity** to visualize which image regions are most critical for the model's classification decisions.

The project demonstrates best practices in deep learning experimentation, including proper data handling, reproducible training pipelines, comprehensive result analysis, and explainable AI techniques.

---

## 👤 Contact

**Author:** Vineet Srivastava

- **LinkedIn:** [https://www.linkedin.com/in/vineetkrsrivastava/]
- **Email:** [communication.vineet@gmail.com]

---

## 🛠️ Tech Stack

### Core Framework
- **PyTorch 2.9.0** - Deep learning framework
- **torchvision** - Computer vision utilities and datasets

### Data Processing & Analysis
- **NumPy** - Numerical computations
- **Pandas** - Data manipulation and results storage
- **PIL (Pillow)** - Image processing

### Visualization
- **Matplotlib** - Plotting and visualization
- **tqdm** - Progress bars

### Development Tools
- **Jupyter Notebook** - Interactive development environment
- **Python 3.8+** - Programming language

---

## 🎯 Objectives

### Primary Objectives

1. **Architecture Experimentation**
   - Investigate the impact of different CNN architectural choices on classification performance
   - Compare shallow vs. deep networks
   - Analyze the effect of pooling strategies, dropout rates, and fully connected layer configurations
   - Identify optimal architecture for Mini-ImageNet classification

2. **Model Interpretability**
   - Understand which image regions the model focuses on for classification
   - Visualize model attention using occlusion sensitivity analysis
   - Assess model localization capabilities

3. **Best Practices Implementation**
   - Implement reproducible training pipelines
   - Comprehensive result tracking and visualization
   - Systematic experimental methodology

---

## 📊 Dataset

### Mini-ImageNet Dataset

- **Total Classes:** 33
- **Image Size:** 84×84 pixels
- **Image Format:** RGB JPEG
- **Dataset Splits:**
  - **Training:** 13,200 images (400 per class)
  - **Validation:** 3,300 images (100 per class)
  - **Test:** 3,300 images (100 per class)
- **Total Images:** 19,800

### Data Preprocessing

- **Resize:** All images resized to 84×84 pixels
- **Normalization:** ImageNet statistics (mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
- **Data Augmentation (Training):**
  - Random horizontal flip (p=0.5)
  - Random rotation (±15 degrees)
- **No Augmentation (Validation/Test):** Applied only during training

---

## 🏗️ Methodology

### Part A: CNN Architecture Experimentation

#### Experimental Configurations

Six different CNN architectures were systematically tested:

1. **Config 1: Shallow Network**
   - 1 convolutional layer (64 filters)
   - 1 FC layer (128 units)
   - No dropout

2. **Config 2: Baseline with Low Dropout**
   - 2 convolutional layers (32, 64 filters)
   - 1 FC layer (128 units)
   - Dropout: 0.1

3. **Config 3: Baseline Standard**
   - 2 convolutional layers (32, 64 filters)
   - 1 FC layer (128 units)
   - Dropout: 0.3

4. **Config 4: No Pooling Strategy**
   - 2 convolutional layers (32, 64 filters)
   - Stride-based downsampling (stride=2)
   - No max pooling

5. **Config 5: Multiple FC Layers**
   - 2 convolutional layers (32, 64 filters)
   - 2 FC layers (256, 128 units)
   - Dropout: 0.3

6. **Config 6: Balanced Architecture**
   - 3 convolutional layers (64, 128, 256 filters)
   - 2 FC layers (512, 256 units)
   - Dropout: 0.3

#### Training Configuration

- **Optimizer:** Adam
- **Learning Rate:** 0.001
- **Loss Function:** Cross-Entropy Loss
- **Batch Size:** 32
- **Epochs:** 5 (per configuration)
- **Device:** CPU

#### Evaluation Metrics

- Training accuracy and loss
- Validation accuracy and loss
- Test accuracy and loss
- Parameter count analysis
- Overfitting assessment (train-val gap)

### Part B: Occlusion Sensitivity Analysis

#### Methodology

Occlusion sensitivity is a model interpretability technique that:

1. **Slides a gray occlusion patch** across the input image
2. **Measures confidence drop** when important regions are occluded
3. **Generates a heatmap** showing region importance

#### Implementation Details

- **Occlusion Window Size:** 5×5 pixels
- **Stride:** 2 pixels
- **Analysis Positions:** ~1,764 per image (84×84 grid)
- **Images Analyzed:** 10 correctly classified, high-confidence test images
- **Visualization:** Heatmaps showing confidence values across image regions

#### Interpretation

- **Red regions:** High importance (confidence drops significantly when occluded)
- **Blue regions:** Low importance (confidence remains stable)
- **Quantitative Analysis:** Confidence drop metrics to assess localization strength

---

## 📈 Results

### Part A: Architecture Comparison

#### Best Performing Configuration

**Config 6: Balanced Architecture**
- **Test Accuracy:** 39.70%
- **Validation Accuracy:** 40.36%
- **Architecture:** 3 Conv layers (64, 128, 256) + 2 FC layers (512, 256)
- **Parameters:** 13,619,233
- **Key Insight:** Balanced depth with multiple FC layers achieved optimal performance

#### Performance Summary

| Configuration | Test Accuracy | Val Accuracy | Parameters | Key Features |
|--------------|---------------|--------------|------------|--------------|
| Config 6 | **39.70%** | 40.36% | 13.6M | Balanced 3-layer CNN |
| Config 5 | 24.94% | 26.91% | 7.3M | Multiple FC layers |
| Config 3 | 14.15% | 15.67% | 3.6M | Baseline with dropout |
| Config 4 | 14.09% | 13.94% | 3.6M | No pooling strategy |
| Config 2 | 3.03% | 3.06% | 3.6M | Low dropout baseline |
| Config 1 | 3.03% | 3.06% | 14.5M | Shallow network |

#### Key Findings

1. **Depth is Critical:** Config 6 (3 Conv layers) achieved 39.70% accuracy, significantly outperforming 2-layer architectures
2. **FC Layer Impact:** Multiple FC layers (Config 5) improved performance to 24.94%, showing the importance of feature learning capacity
3. **Dropout Effect:** Moderate dropout (0.3) in Config 3 (14.15%) outperformed low dropout (0.1) in Config 2 (3.03%)
4. **Pooling Strategy:** Max pooling (Config 3: 14.15%) slightly outperformed stride-based downsampling (Config 4: 14.09%)
5. **Architecture Balance:** Config 6's balanced architecture (3 Conv + 2 FC layers) achieved the best performance

#### Performance Trends

- **1 Conv Layer:** 3.03% accuracy (Config 1)
- **2 Conv Layers:** Average 10.55% accuracy (Configs 2, 3, 4, 5)
- **3 Conv Layers:** 39.70% accuracy (Config 6)

**Insight:** Significant performance jump from 2 to 3 convolutional layers, demonstrating that depth is crucial for this dataset. The balanced architecture with 3 Conv layers and 2 FC layers achieved nearly 3x better performance than 2-layer architectures.

### Part B: Occlusion Sensitivity Results

#### Quantitative Analysis

- **Average Original Confidence:** 0.558
- **Average Minimum Confidence:** 0.533
- **Average Confidence Drop:** 0.025
- **Localization Strength:** **WEAK** - Model relies on distributed/contextual features
- **Images Analyzed:** 10 correctly classified test images

#### Key Observations

1. **Weak Spatial Localization:** The model shows minimal sensitivity to specific image regions
2. **Distributed Features:** Classification relies on distributed patterns rather than localized objects
3. **Context Dependency:** Model may be using contextual information across the entire image
4. **Improvement Opportunity:** Stronger spatial attention mechanisms could improve performance

#### Misclassification Analysis

Most common confusion patterns:
- `african_hunting_dog` → `cocktail_shaker` (6 times)
- `african_hunting_dog` → `spider_web` (4 times)
- `african_hunting_dog` → `catamaran` (4 times)

**Insight:** Model struggles with visually similar classes, suggesting need for better feature discrimination.

---

## 📁 Project Structure

```
CNN-PYTORCH-MINI-IMAGENET-SOLUTION/
│
├── module4projectTrial.ipynb    # Main Jupyter notebook with all code
├── README.md                     # This file
│
├── mini_imagenet_dataset/        # Dataset directory (not in repo)
│   └── 5/
│       ├── train/               # Training images (33 classes)
│       ├── val/                 # Validation images (33 classes)
│       └── test/                # Test images (33 classes)
│
└── Generated Outputs/           # Results and visualizations
    ├── part_a_results.csv       # Experimental results table
    ├── part_a_training_curves_acc.png
    ├── part_a_training_curves_loss.png
    ├── part_a_comparison.png    # Accuracy comparison chart
    ├── part_a_misclassified.png # Misclassification examples
    └── part_b_occlusion_image_*.png  # Occlusion sensitivity visualizations
```

---

## 🚀 Getting Started

### Prerequisites

```bash
Python 3.8+
pip install torch torchvision numpy pandas matplotlib pillow tqdm jupyter
```

### Installation

1. **Clone the repository**
   ```bash
   git clone https://github.com/yourusername/pytorch-cnn-image-classification-mini-imagenet.git
   cd pytorch-cnn-image-classification-mini-imagenet
   ```

2. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

3. **Download the dataset**
   - The notebook includes automatic download functionality
   - Dataset URL: [Mini-ImageNet Dataset](https://owncloud.iitd.ac.in/nextcloud/index.php/s/W3dNgKKHBQo4eAN)
   - Or manually download and extract to `./mini_imagenet_dataset/`

4. **Run the notebook**
   ```bash
   jupyter notebook module4projectTrial.ipynb
   ```

### Usage

1. **Run Part A:** Execute cells sequentially to train all 6 configurations
2. **View Results:** Check generated CSV and visualization files
3. **Run Part B:** Execute occlusion sensitivity analysis on selected images
4. **Analyze Outputs:** Review heatmaps and quantitative metrics

---

## 🔬 Experimental Design

### Controlled Variables

- Same dataset splits for all experiments
- Same data augmentation strategy
- Same optimizer (Adam) and learning rate (0.001)
- Same number of training epochs (5)
- Same batch size (32)

### Independent Variables

- Number of convolutional layers (1-4)
- Number of filters per layer
- Number of fully connected layers
- Dropout rate (0, 0.1, 0.3)
- Pooling strategy (max pooling vs. stride-based)

### Dependent Variables

- Test accuracy
- Validation accuracy
- Training accuracy
- Model parameter count
- Training time

---

## 📊 Visualizations

The project generates several visualization outputs:

1. **Training Curves:** Accuracy and loss plots for all configurations
2. **Performance Comparison:** Bar chart comparing test accuracies
3. **Misclassification Examples:** Visual analysis of model errors
4. **Occlusion Sensitivity Heatmaps:** Spatial importance visualization
5. **Results Table:** Comprehensive CSV with all metrics

---

## 🎓 Key Learnings

### Architecture Insights

1. **Depth is Critical:** 3 convolutional layers (Config 6) achieved 39.70% accuracy, nearly 3x better than 2-layer architectures
2. **FC Layers Enhance Learning:** Multiple FC layers (Config 5: 24.94%) significantly improved over single FC layer (Config 3: 14.15%)
3. **Pooling Strategy:** Max pooling slightly outperformed stride-based downsampling, but the difference was marginal
4. **Dropout Prevents Overfitting:** Moderate dropout (0.3) in Config 3 (14.15%) dramatically outperformed low dropout (0.1) in Config 2 (3.03%)

### Model Behavior Insights

1. **Distributed Feature Learning:** Occlusion sensitivity analysis shows weak spatial localization (0.025 average confidence drop), indicating the model uses distributed patterns rather than localized features
2. **Context Dependency:** Classification relies on global image context across the entire image
3. **Performance Improvement:** The best model (Config 6) achieved 39.70% accuracy, demonstrating significant learning capability with proper architecture design

### Best Practices Demonstrated

1. **Systematic Experimentation:** Controlled experiments with clear variables
2. **Comprehensive Evaluation:** Multiple metrics and visualizations
3. **Reproducibility:** Fixed random seeds and documented configurations
4. **Interpretability:** Model explainability techniques for understanding behavior

---

## 📝 License

This project is licensed under the MIT License - see the LICENSE file for details.

---

## 🙏 Acknowledgments

- **PyTorch Team** - For the excellent deep learning framework
- **Open Source Community** - For the amazing tools and libraries

---

**⭐ If you found this project helpful, please consider giving it a star!**
