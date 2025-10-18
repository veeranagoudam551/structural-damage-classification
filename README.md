# Project: Structural Damage Classification

This project aims to classify images of buildings as either "damaged" or "undamaged" using various machine learning models. The primary goal is to compare traditional machine learning algorithms against modern deep learning-based approaches for this computer vision task.

## Dataset

The dataset used is the PEER Hub ImageNet (PHI-Net) dataset, which contains images of structures post-earthquake.

[TRAIN AND TEST DATASET LINK](https://drive.google.com/drive/folders/1xhYken0KYLR64rP8YyRUcP2GHpfYckPm?usp=sharing)
* **Training Set**: 11,811 images
* **Test Set**: 1,460 images
* **Classes**:
    * `0`: Damaged
    * `1`: Undamaged
* **Image Dimensions**: 224x224x3 (RGB)

## Methodology

A common challenge with image data for traditional machine learning models is the high dimensionality (224 * 224 * 3 = 150,528 features per image). To overcome this and avoid the "curse of dimensionality," we used a feature extraction approach.

1.  **Feature Extraction**: A pre-trained **MobileNetV2** Convolutional Neural Network (CNN), originally trained on the large ImageNet dataset, was used as a feature extractor. The final classification layer of the network was removed, and each image was passed through it to generate a compact, 1280-dimension feature vector. This vector represents the high-level visual features of the image (like textures, shapes, and patterns) in a format that traditional ML models can effectively use. This technique is known as **transfer learning**.

2.  **Model Training**: The extracted features were then used to train and evaluate three different classification algorithms:
    * **K-Nearest Neighbors (KNN)**
    * **Logistic Regression**
    * **Decision Tree**

3.  **Hyperparameter Tuning**: To find the optimal settings for each model, we used `GridSearchCV` with 5-fold cross-validation. This automated process searches for the best combination of parameters (e.g., the number of neighbors for KNN or the tree depth) to maximize accuracy.

4.  **Evaluation**: Models were evaluated based on their accuracy on both the training and test sets. We also generated confusion matrices and ROC curves to provide a more detailed performance analysis.

## Results

After training and tuning, the models achieved the following accuracies on the unseen test data:

| Model                | Training Accuracy | Test Accuracy |
| -------------------- | ----------------- | ------------- |
| K-Nearest Neighbors  | 1.000             | 0.762         |
| Logistic Regression  | 0.843             | 0.759         |
| Decision Tree        | 0.721             | 0.688         |

### Performance Analysis

* **K-Nearest Neighbors (KNN)** and **Logistic Regression** were the top-performing models, achieving similar test accuracies of around 76%. The ROC curve analysis confirms this, with both models having an AUC of **0.86**, indicating strong classification ability.
* The **Decision Tree** model performed the worst, with a test accuracy of 68.8% and a lower AUC of 0.76.
* The learning curves reveal that the **KNN model significantly overfit** the training data (100% training accuracy). **Logistic Regression**, however, showed a much better balance between training and validation performance, making it the most robust and reliable model among the three.

# Learning Curves
<img width="536" height="393" alt="image" src="https://github.com/user-attachments/assets/0a1ca297-15c4-4e8e-9b26-87b9005a7177" />
<img width="547" height="393" alt="image-1" src="https://github.com/user-attachments/assets/8a087d73-4bfa-4247-bb9e-eb72fbbb6ff7" />
<img width="536" height="393" alt="image-2" src="https://github.com/user-attachments/assets/db2e9039-08d1-4c7e-8e7d-0a0b64c29c5e" />
*Figure 1: Learning curves showing overfitting in the Decision Tree (left) and better generalization in Logistic Regression (right).*

# ROC Curves
<img width="536" height="470" alt="image-3" src="https://github.com/user-attachments/assets/478f9e7e-f826-43a8-9f96-947c72454610" />

*Figure 2: ROC curves comparing the performance of all three models. Higher and more leftward curves are better.*

## Comparison with the Original Paper

The results from our approach, which leverages modern deep learning for feature extraction, are significantly better than the baseline results reported in the original paper for the same classical algorithms.

| Model               | Original Paper's Test Accuracy | Our Test Accuracy (with CNN Features) | Improvement |
| ------------------- | ------------------------------ | ------------------------------------- | ----------- |
| KNN                 | 52.9%                          | **76.2%** | +23.3%      |
| Logistic Regression | 54.7%                          | **75.9%** | +21.2%      |

This dramatic improvement demonstrates the power of using deep learning features. Instead of relying on raw pixel values, which are noisy and less informative, we used features learned by a model trained on millions of images. This gave the simpler machine learning algorithms much more meaningful data to work with, resulting in significantly higher accuracy.

## Conclusion

This project successfully demonstrates that while traditional machine learning models struggle with raw image data, their performance can be dramatically enhanced by using features extracted from a pre-trained Convolutional Neural Network. The combination of **MobileNetV2** for feature extraction and a **Logistic Regression** classifier provided the best balance of high accuracy and resistance to overfitting, achieving a final test accuracy of nearly **76%**. This hybrid approach is both computationally efficient and highly effective for image classification tasks.
