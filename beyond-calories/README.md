# Beyond Calories: Multimodal Nutrition Prediction

Deep learning final project (Sacramento State, Spring 2026). From a food photo and its ingredient list, the models predict calories, fat, carbs, and protein, plus a health label (healthy, moderate, or indulgent), using 475 dishes from Google's Nutrition5k dataset.

![Architecture](docs/architecture.svg)

## Models
Three models with the same output heads, built in TensorFlow/Keras on a Colab GPU:
1. **Baseline:** fully connected network
2. **CNN:** frozen ResNet50 pretrained on ImageNet
3. **Multimodal:** ResNet50 image features + DistilBERT embeddings of the ingredient text + a small MLP over synthetic lifestyle data

## Results
| Model | Health-label accuracy |
|---|---|
| Baseline | 48.6% |
| CNN (ResNet50) | 61.1% |
| Multimodal | **65.3%** |

The multimodal model also reached a calorie R² of 0.64 and cut calorie error from 108 to 74 kcal.

**Finding:** adding a redundant modality can hurt. The CNN beat the multimodal model on carbs, because foods like rice and pasta are already obvious from the photo.

## What I'd change
- Data augmentation and fine-tuning the top ResNet layers to reduce overfitting on a small dataset
- Real lifestyle data instead of synthetic

## Files
- `notebooks/beyond_calories.ipynb`: training and evaluation
- `notebooks/preprocess.ipynb`: data preprocessing
- `docs/report.pdf`: full write-up
- Data is not included. Nutrition5k is available from Google Research.
