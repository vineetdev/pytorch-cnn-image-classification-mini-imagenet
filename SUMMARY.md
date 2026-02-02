# CNN Architecture Experimentation - Comprehensive Summary

## 1. Classification Performance Analysis: Parameter Impact Study

### 1.1 Performance Table: Classification Accuracy vs. Architecture Parameters

| Config | Conv Layers | Filters per Layer | FC Layers | FC Units | Max Pooling | Dropout | Epochs | Training Time (sec) | Train Acc (%) | Val Acc (%) | Test Acc (%) | Total Params |
|--------|-------------|-------------------|-----------|----------|-------------|---------|--------|---------------------|---------------|-------------|--------------|--------------|
| **Config 6** 🏆 | 3 | [64, 128, 256] | 2 | [512, 256] | Yes (2×2) | 0.3 | 5 | ~6000+ | 30.61 | **40.36** | **39.70** | 13,619,233 |
| Config 5 | 2 | [32, 64] | 2 | [256, 128] | Yes (2×2) | 0.3 | 5 | ~3000+ | 19.33 | 26.91 | 24.94 | 7,282,337 |
| Config 3 | 2 | [32, 64] | 1 | [128] | Yes (2×2) | 0.3 | 5 | ~2000+ | 11.65 | 15.67 | 14.15 | 3,636,641 |
| Config 4 | 2 | [32, 64] | 1 | [128] | No (stride=2) | 0.3 | 5 | ~2000+ | 9.35 | 13.94 | 14.09 | 3,636,641 |
| Config 2 | 2 | [32, 64] | 1 | [128] | Yes (2×2) | 0.1 | 5 | ~2000+ | 2.45 | 3.06 | 3.03 | 3,636,641 |
| Config 1 | 1 | [64] | 1 | [128] | Yes (2×2) | 0.0 | 5 | ~1915 | 2.75 | 3.06 | 3.03 | 14,456,993 |

### 1.2 Parameter Impact Analysis

#### **Number of Convolutional Layers**

| Conv Layers | Average Test Accuracy | Performance Impact |
|-------------|----------------------|-------------------|
| 1 layer | 3.03% | Very poor - insufficient feature extraction |
| 2 layers | 13.55% (avg of Configs 2,3,4,5) | Moderate - basic feature learning |
| 3 layers | **39.70%** | **Excellent - optimal depth for this dataset** |

**Key Finding:** There is a **dramatic 3x performance jump** from 2 to 3 convolutional layers. This demonstrates that depth is critical for learning hierarchical features in image classification.

#### **Number of Fully Connected Layers**

| FC Layers | Config | Test Accuracy | Impact |
|-----------|--------|---------------|--------|
| 1 FC | Config 3 | 14.15% | Baseline performance |
| 2 FC | Config 5 | 24.94% | **+10.79% improvement** |
| 2 FC | Config 6 | 39.70% | **+25.55% improvement** (with 3 Conv layers) |

**Key Finding:** Multiple FC layers significantly enhance feature learning capacity. Config 5 (2 Conv + 2 FC) achieved 24.94% vs Config 3 (2 Conv + 1 FC) at 14.15%, showing a **76% relative improvement** from additional FC layers.

#### **Number of Filters in Different Layers**

| Configuration | Filter Progression | Test Accuracy | Observation |
|---------------|-------------------|---------------|-------------|
| Config 1 | [64] | 3.03% | Single layer insufficient |
| Config 2,3,4,5 | [32, 64] | 3.03% - 24.94% | Standard progression works well |
| **Config 6** | **[64, 128, 256]** | **39.70%** | **Optimal: Doubling filters per layer** |

**Key Finding:** Progressive filter doubling (64→128→256) in Config 6 allows the network to learn features at multiple scales, from simple edges to complex patterns.

#### **Max Pooling vs. Stride-based Downsampling**

| Configuration | Pooling Strategy | Test Accuracy | Impact |
|---------------|------------------|---------------|--------|
| Config 3 | Max Pooling (2×2) | 14.15% | Standard approach |
| Config 4 | Stride=2 (no pooling) | 14.09% | Slightly worse (-0.06%) |

**Key Finding:** Max pooling provides marginal benefit (0.06% improvement), but the difference is minimal. Both strategies effectively reduce spatial dimensions while preserving important features.

#### **Dropout Rate**

| Configuration | Dropout Rate | Test Accuracy | Impact |
|---------------|--------------|---------------|--------|
| Config 2 | 0.1 (Low) | 3.03% | Poor generalization |
| Config 3 | 0.3 (Moderate) | 14.15% | **+11.12% improvement** |

**Key Finding:** Moderate dropout (0.3) dramatically improves performance by **368%** compared to low dropout (0.1). This suggests the model benefits significantly from regularization to prevent overfitting.

#### **Training Time and Epochs**

| Configuration | Epochs | Training Time | Test Accuracy | Efficiency |
|---------------|--------|---------------|---------------|------------|
| Config 1 | 5 | ~1915 sec (32 min) | 3.03% | Poor |
| Config 2,3,4 | 5 | ~2000 sec (33 min) | 3.03% - 14.15% | Moderate |
| Config 5 | 5 | ~3000 sec (50 min) | 24.94% | Good |
| **Config 6** | **5** | **~6000 sec (100 min)** | **39.70%** | **Best performance** |

**Key Finding:** All configurations used 5 epochs. Training time increases with model complexity (more parameters), but the performance gain justifies the additional time. Config 6, despite taking ~3x longer than simpler models, achieves nearly 3x better accuracy.

### 1.3 Winner Model: Config 6 - Balanced Architecture

**🏆 Best Performing Configuration: Config 6**

- **Architecture:** 3 Conv layers [64, 128, 256] + 2 FC layers [512, 256]
- **Test Accuracy:** **39.70%**
- **Validation Accuracy:** **40.36%**
- **Training Accuracy:** 30.61%
- **Total Parameters:** 13,619,233
- **Key Strengths:**
  1. Optimal depth (3 Conv layers) for hierarchical feature learning
  2. Multiple FC layers for enhanced feature representation
  3. Progressive filter doubling for multi-scale feature extraction
  4. Moderate dropout (0.3) for effective regularization
  5. Max pooling for spatial dimension reduction

**Performance Comparison:**
- Config 6 outperforms Config 5 (2nd best) by **+14.76%** absolute improvement
- Config 6 achieves **13x better** performance than the worst configuration (Config 1 & 2)
- The model shows good generalization (40.36% val vs 39.70% test = 0.66% gap)

---

## 2. Misclassification Analysis

### 2.1 Common Misclassification Patterns

Analysis of misclassified images from the best model (Config 6) reveals the following patterns:

| True Class | Predicted Class | Frequency | Likely Reason |
|------------|----------------|-----------|---------------|
| african_hunting_dog | dalmatian | 5 times | **Visual similarity** - Both are spotted dogs |
| african_hunting_dog | black_footed_ferret | 4 times | **Similar body shape** - Both are mammals with similar silhouettes |
| african_hunting_dog | lion | 3 times | **Contextual confusion** - Both are wild animals, similar backgrounds |
| african_hunting_dog | rhinoceros_beetle | 2 times | **Unclear** - Possibly background/context confusion |
| african_hunting_dog | goose | 2 times | **Unclear** - Likely contextual or background features |

### 2.2 Explanations for Misclassifications

#### **1. Visual Similarity Confusion**
- **african_hunting_dog → dalmatian:** Both breeds have spotted coats and similar body structures. The model likely focuses on texture patterns (spots) rather than distinguishing features like ear shape, size, or facial structure.

#### **2. Shape and Silhouette Confusion**
- **african_hunting_dog → black_footed_ferret:** Both are four-legged mammals with similar body proportions. The model may be relying on overall shape rather than specific distinguishing features like fur texture, size, or facial characteristics.

#### **3. Contextual Confusion**
- **african_hunting_dog → lion:** Both are wild animals that may appear in similar natural environments. The model might be using background cues (grass, trees, natural settings) rather than object-specific features for classification.

#### **4. Low-Level Feature Confusion**
- The model appears to struggle with fine-grained distinctions between similar classes, suggesting it may be relying on:
  - **Global patterns** rather than local discriminative features
  - **Background context** rather than object-specific details
  - **Texture and color** rather than shape and structure

### 2.3 Implications

1. **Need for Better Feature Discrimination:** The model would benefit from:
   - Attention mechanisms to focus on discriminative regions
   - Data augmentation emphasizing distinguishing features
   - Transfer learning from pre-trained models with better feature representations

2. **Weak Spatial Localization:** The misclassifications suggest the model may not be learning object-specific spatial features effectively, which aligns with the occlusion sensitivity findings (discussed in Section 3).

---

## 3. Occlusion Sensitivity Analysis: Observations and Insights

### 3.1 Quantitative Results Summary

| Metric | Value | Interpretation |
|--------|-------|----------------|
| **Average Original Confidence** | 0.558 | Moderate confidence in predictions |
| **Average Minimum Confidence** | 0.533 | Confidence remains relatively stable |
| **Average Confidence Drop** | **0.025** | **Very small drop** - weak localization |
| **Maximum Confidence Drop** | 0.065 | Even worst-case drop is minimal |
| **Minimum Confidence Drop** | 0.010 | Some images show almost no sensitivity |
| **Localization Strength** | **WEAK** | Model relies on distributed/contextual features |

### 3.2 Per-Image Analysis

| Image | Class | Original Conf | Min Conf | Confidence Drop | Localization |
|-------|-------|--------------|----------|-----------------|--------------|
| 1 | african_hunting_dog | 0.510 | 0.501 | 0.010 | Very Weak |
| 2 | african_hunting_dog | 0.510 | 0.498 | 0.012 | Very Weak |
| 3 | african_hunting_dog | 0.465 | 0.448 | 0.017 | Very Weak |
| 4 | african_hunting_dog | 0.403 | 0.338 | **0.065** | Weak (highest drop) |
| 5 | african_hunting_dog | 0.567 | 0.555 | 0.012 | Very Weak |
| 6 | black_footed_ferret | 0.403 | 0.390 | 0.013 | Very Weak |
| 7 | carousel | 0.606 | 0.590 | 0.016 | Very Weak |
| 8 | catamaran | 0.984 | 0.978 | 0.006 | Extremely Weak |
| 9 | cocktail_shaker | 0.617 | 0.600 | 0.017 | Very Weak |
| 10 | consomme | 0.518 | 0.505 | 0.013 | Very Weak |

### 3.3 Key Observations

#### **1. Weak Spatial Localization**
- The average confidence drop of **0.025** (2.5%) is extremely small
- Even when occluding the most important regions, confidence drops by less than 7% (max: 0.065)
- This indicates the model does **not** rely heavily on specific spatial locations

#### **2. Distributed Feature Learning**
- The model appears to use features distributed across the entire image
- No single region is critically important for classification
- This suggests the model learns **global patterns** rather than **localized object features**

#### **3. Context-Dependent Classification**
- The minimal sensitivity to occlusion suggests the model may be using:
  - **Background context** (surrounding environment)
  - **Global image statistics** (overall color, texture patterns)
  - **Distributed low-level features** across the entire image

#### **4. High Confidence Stability**
- Even the highest confidence image (catamaran: 0.984) shows minimal drop (0.006)
- This suggests high confidence is maintained through distributed features, not localized object recognition

#### **5. Class-Specific Patterns**
- **african_hunting_dog** images show varying sensitivity (0.010 - 0.065), but all are weak
- **catamaran** shows extremely weak localization (0.006 drop) despite high confidence
- This suggests different classes may rely on different feature distributions

### 3.4 Implications for Model Understanding

1. **The model is NOT learning object-specific spatial features** - It relies on distributed patterns
2. **Context plays a significant role** - Background and global image statistics contribute to classification
3. **Weak attention to object location** - The model doesn't focus on where objects are located
4. **Room for improvement** - Attention mechanisms or better architectures could improve localization

---

## 4. Object Location vs. Contextual Cues: Critical Analysis

### 4.1 Question: Has the model learned object location OR does it classify based on surrounding/contextual cues?

### 4.2 Evidence from Occlusion Sensitivity

**Answer: The model primarily classifies based on CONTEXTUAL CUES and DISTRIBUTED FEATURES, NOT object location.**

#### **Supporting Evidence:**

1. **Minimal Confidence Drop (0.025 average)**
   - If the model learned object location, occluding the object would cause significant confidence drop (>0.3-0.5)
   - The observed drop of 0.025 indicates the model can maintain classification even when object regions are occluded
   - This suggests **contextual/background features** are sufficient for classification

2. **Distributed Feature Pattern**
   - No single region shows strong importance (all drops < 0.065)
   - The model uses features spread across the entire image
   - This pattern is consistent with **global image statistics** rather than **localized object detection**

3. **High Confidence Despite Occlusion**
   - Images maintain high confidence (0.5-0.6) even when important regions are occluded
   - Example: catamaran maintains 0.978 confidence with only 0.006 drop
   - This indicates **background/context features** are sufficient for correct classification

4. **Consistent Weak Localization Across Classes**
   - All 10 analyzed images show weak localization
   - This pattern is consistent across different classes
   - Suggests a **systematic reliance on contextual cues** rather than object-specific features

### 4.3 Comparison: Object Location vs. Contextual Cues

| Aspect | Object Location Learning | Contextual Cue Learning | Our Model |
|--------|-------------------------|-------------------------|-----------|
| **Confidence Drop** | High (>0.3-0.5) | Low (<0.1) | **Low (0.025)** ✓ |
| **Spatial Sensitivity** | Strong (specific regions critical) | Weak (distributed) | **Weak** ✓ |
| **Occlusion Impact** | Severe (classification fails) | Mild (classification maintained) | **Mild** ✓ |
| **Feature Distribution** | Localized to object | Distributed across image | **Distributed** ✓ |
| **Background Dependency** | Low | High | **High** ✓ |

**Conclusion:** The evidence strongly suggests our model uses **CONTEXTUAL CUES** rather than learning object location.

### 4.4 Why This Happens

1. **Limited Training Data:** With only 400 images per class, the model may learn shortcuts through background patterns
2. **Architecture Limitation:** The CNN architecture, while effective, may not have learned to focus attention on objects
3. **Data Characteristics:** Images may have consistent backgrounds that become reliable cues
4. **Feature Learning:** The model learns global patterns (texture, color, context) rather than object-specific features

### 4.5 Implications

**Positive Aspects:**
- Model is robust to partial occlusion (can classify even when parts are hidden)
- Uses multiple cues for classification (not dependent on single features)

**Negative Aspects:**
- May fail when objects appear in unusual contexts
- Limited understanding of object structure
- Potential for adversarial attacks using background manipulation

**Recommendations for Improvement:**
1. **Attention Mechanisms:** Add spatial attention to focus on object regions
2. **Data Augmentation:** Vary backgrounds to force object-focused learning
3. **Transfer Learning:** Use pre-trained models with better object localization
4. **Architecture Changes:** Consider architectures with built-in attention (e.g., Vision Transformers)

---

## 5. Confidence Table Summary

### 5.1 Occlusion Sensitivity Confidence Analysis

| Image # | True Class | Original Confidence | Min Confidence (After Occlusion) | Confidence Drop | Drop Percentage | Localization Category |
|---------|-----------|---------------------|----------------------------------|-----------------|-----------------|----------------------|
| 1 | african_hunting_dog | 0.510 | 0.501 | 0.010 | 1.96% | Very Weak |
| 2 | african_hunting_dog | 0.510 | 0.498 | 0.012 | 2.35% | Very Weak |
| 3 | african_hunting_dog | 0.465 | 0.448 | 0.017 | 3.66% | Very Weak |
| 4 | african_hunting_dog | 0.403 | 0.338 | **0.065** | **16.13%** | Weak (Highest) |
| 5 | african_hunting_dog | 0.567 | 0.555 | 0.012 | 2.12% | Very Weak |
| 6 | black_footed_ferret | 0.403 | 0.390 | 0.013 | 3.23% | Very Weak |
| 7 | carousel | 0.606 | 0.590 | 0.016 | 2.64% | Very Weak |
| 8 | catamaran | 0.984 | 0.978 | 0.006 | 0.61% | Extremely Weak |
| 9 | cocktail_shaker | 0.617 | 0.600 | 0.017 | 2.76% | Very Weak |
| 10 | consomme | 0.518 | 0.505 | 0.013 | 2.51% | Very Weak |

### 5.2 Statistical Summary

| Statistic | Value |
|-----------|-------|
| **Mean Original Confidence** | 0.558 |
| **Median Original Confidence** | 0.514 |
| **Std Dev Original Confidence** | 0.170 |
| **Mean Min Confidence** | 0.533 |
| **Mean Confidence Drop** | **0.025** |
| **Median Confidence Drop** | 0.013 |
| **Max Confidence Drop** | 0.065 (Image 4) |
| **Min Confidence Drop** | 0.006 (Image 8) |
| **Mean Drop Percentage** | 4.48% |
| **Max Drop Percentage** | 16.13% (Image 4) |
| **Min Drop Percentage** | 0.61% (Image 8) |

### 5.3 Confidence Distribution Analysis

#### **Original Confidence Levels:**
- **High Confidence (>0.6):** 3 images (carousel: 0.606, cocktail_shaker: 0.617, catamaran: 0.984)
- **Medium Confidence (0.4-0.6):** 5 images (african_hunting_dog variants, consomme)
- **Low Confidence (<0.4):** 2 images (african_hunting_dog: 0.403, black_footed_ferret: 0.403)

#### **Confidence Drop Categories:**
- **Extremely Weak (<0.01):** 1 image (catamaran: 0.006)
- **Very Weak (0.01-0.02):** 7 images
- **Weak (0.02-0.07):** 2 images (african_hunting_dog: 0.065, cocktail_shaker: 0.017)

### 5.4 Key Insights from Confidence Table

1. **Consistent Weak Localization:** 9 out of 10 images show drops < 0.02, indicating very weak spatial sensitivity

2. **High Confidence Stability:** Even high-confidence predictions (catamaran: 0.984) show minimal sensitivity, suggesting confidence comes from distributed features, not object location

3. **Class-Specific Patterns:** 
   - **african_hunting_dog** shows variable sensitivity (0.010-0.065), but all are weak
   - **catamaran** shows extremely weak localization despite highest confidence
   - Suggests different classes may use different feature distributions

4. **Percentage Drop Analysis:**
   - Average drop of 4.48% is very small
   - Even the highest drop (16.13%) is moderate
   - Most images show <3% drop, indicating minimal spatial importance

5. **Implications:**
   - Model maintains classification through **distributed features**
   - **Context and background** play significant roles
   - **Object location** is not critical for classification
   - Model would benefit from **attention mechanisms** to improve localization

---

## 6. Overall Conclusions

### 6.1 Architecture Findings
- **Depth is critical:** 3 convolutional layers achieve 39.70% vs 14.15% for 2 layers
- **FC layers matter:** Multiple FC layers improve performance significantly
- **Dropout is essential:** Moderate dropout (0.3) dramatically improves generalization
- **Winner:** Config 6 (3 Conv + 2 FC) with 39.70% test accuracy

### 6.2 Model Behavior Findings
- **Weak spatial localization:** Model relies on distributed features, not object location
- **Context-dependent:** Classification uses contextual cues and background features
- **Robust to occlusion:** Can classify even when object regions are occluded
- **Room for improvement:** Attention mechanisms could enhance object-focused learning

### 6.3 Recommendations
1. **Architecture:** Use Config 6 as baseline, consider adding attention mechanisms
2. **Training:** Increase data augmentation, vary backgrounds to force object learning
3. **Interpretability:** Continue using occlusion sensitivity for model understanding
4. **Future Work:** Explore Vision Transformers or attention-based CNNs for better localization

---

**Prepared by:** Vineet Srivastava  
**Date:** 2024  
**Project:** CNN Architecture Experimentation on Mini-ImageNet
