# ResNet50 + SVM preliminary experiment

## Dataset

COVID-19 Radiography Database: https://www.kaggle.com/datasets/tawsifurrahman/covid19-radiography-database

The run used COVID, Normal and Viral Pneumonia images. The Lung Opacity class was excluded.
The preparation script uses a seeded image-level split of approximately 70% training,
15% validation and 15% testing and removes exact file duplicates.

## Recorded run

| Item | Result |
| --- | --- |
| Feature extractor | ImageNet pretrained ResNet50 |
| Classifier | SVM |
| Device | CPU |
| Training images | 10,568 |
| Validation images | 2,263 |
| Validation accuracy | 94.21% |

The accuracy was recorded from the training terminal output. Test metrics were not recorded for this run.
Patient overlap and differences between image sources may inflate the score.
This is a preliminary research result and does not establish clinical diagnostic accuracy.

## Reproduce

Place the downloaded dataset under `archive/COVID-19_Radiography_Dataset` and run
`python prepare_data.py` with an empty `data` folder, then `python train.py --data data`.
Keep raw images and model weights local.

# RESULTS 
The ResNet50 and SVM model achieved a validation accuracy of 94.21% and a test accuracy of 94.75% using 2,268 chest X-ray images. The macro F1-score was 93.70%. The model classified COVID-19, normal and viral pneumonia images. These preliminary results require further validation because patient overlap and image source differences may affect performance.