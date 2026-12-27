# Cat vs Dog Classifier

Classifies a pet photo as a cat or a dog using transfer learning.

- **Model:** ResNet18, with only the last layer retrained
- **Data:** Oxford-IIIT Pet dataset
- **Training:** 3 epochs
- **Test accuracy:** 98.5%

## Run it
Open the notebook in Google Colab, select a T4 GPU and run the cells in order.

## Limitations
- Gives only one label, so a photo with both a cat and a dog was labelled "Cat".
- Anything else, such as a chair, is still labelled cat or dog.
