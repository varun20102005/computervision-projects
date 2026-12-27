# Plant Leaf Disease Detector

Identifies the plant and disease from a leaf photo, using transfer learning
and fine-tuning.

## Model and data
- **Model:** ResNet18, pretrained on ImageNet
- **Data:** PlantVillage (38 classes, about 54,000 images)
- **Split:** 80% training, 20% testing
- **Augmentation:** crop, flip, rotation and colour changes

## How it works
1. Download the PlantVillage images.
2. Freeze ResNet18 and train a new last layer for 3 epochs.
3. Unfreeze the last block and fine-tune for 3 more epochs.
4. Show the top 3 predictions for an uploaded photo, with a warning
   if the top score is below 70%.

## Results

| Stage | Test accuracy |
|---|---|
| Last layer only | 92.4% |
| Fine-tuned | 97.8% |

## Real-world tests

A field photo of tomato early blight was wrongly predicted as late blight.

| Model | Late blight (wrong) | Early blight (correct) |
|---|---|---|
| Last layer only | 67.0% | 19.7% |
| Fine-tuned | 89.0% | 11.0% |

A banana leaf, which is not in the dataset, was predicted by the first model
as corn Northern Leaf Blight (54.1%).

## Limitations
- Higher accuracy on PlantVillage did not fix the field photo above.
- Training images have plain backgrounds, unlike real fields.
- The random split can put photos of the same leaf in both training and
  testing, which may inflate accuracy.
- Plants outside the dataset are still given one of the 38 labels.
- A high confidence score does not guarantee a correct answer.

## How to run
1. Open `plant_disease.ipynb` in Google Colab.
2. Select **Runtime → Change runtime type → T4 GPU**.
3. Run the cells in order and upload a leaf photo when asked.

## Next steps
- Train with field photos, for example from the PlantDoc dataset.
- Add more plants, such as banana.

## Tools
Python, PyTorch, torchvision, Pillow, Matplotlib, Google Colab
