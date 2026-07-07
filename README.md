# PneumoniaMNIST Deep Learning Comparison

A comparative deep learning project for **binary pneumonia classification from chest X-ray images** using the PneumoniaMNIST benchmark.

The repository compares four architectures:

1. Baseline CNN
2. Enhanced CNN
3. ResNet-18 with ImageNet transfer learning
4. DenseNet-121 with ImageNet transfer learning

## Repository structure

```text
pneumoniamnist-deep-learning-comparison/
├── pneumonia_classification.py
├── results/
│   ├── reported_course_run.csv
│   └── README.md
├── outputs/
│   └── README.md
├── models/
│   └── README.md
├── README.md
├── requirements.txt
├── CITATION.cff
└── LICENSE
```

## Dataset

This project uses **PneumoniaMNIST**, part of the MedMNIST benchmark collection.

The task is binary classification:

```text
0 = Normal
1 = Pneumonia
```

The official dataset partitions used by the script are:

| Split | Images |
|---|---:|
| Train | 4,708 |
| Validation | 524 |
| Test | 624 |
| Total | 5,856 |

The training set is imbalanced toward pneumonia cases.

## Experimental pipeline

```text
PneumoniaMNIST
        │
        ├── CNN branch
        │      ├── 28×28 grayscale
        │      ├── tensor conversion
        │      └── normalization
        │
        └── pretrained branch
               ├── resize to 224×224
               ├── grayscale → 3 channels
               ├── ImageNet normalization
               └── training-only augmentation
                         │
                         ▼
        ┌────────────────────────────┐
        │ Baseline CNN               │
        │ Enhanced CNN               │
        │ ResNet-18                  │
        │ DenseNet-121               │
        └────────────────────────────┘
                         │
                         ▼
               validation monitoring
                         │
                         ▼
                  early stopping
                         │
                         ▼
                 held-out test set
                         │
                         ▼
        Accuracy · Precision · Recall
               F1-score · ROC AUC
```

## Preprocessing

### Baseline CNN and Enhanced CNN

Images remain at their native resolution:

```text
28 × 28 pixels
1 grayscale channel
```

Normalization:

```text
mean = 0.5
std  = 0.5
```

### ResNet-18 and DenseNet-121

Images are transformed to:

```text
224 × 224 pixels
3 channels
```

The grayscale image is replicated to three channels for compatibility with ImageNet-pretrained architectures.

ImageNet normalization is used:

```text
mean = [0.485, 0.456, 0.406]
std  = [0.229, 0.224, 0.225]
```

Training-only augmentation consists of:

```text
RandomHorizontalFlip(p=0.5)
RandomRotation(10°)
```

Validation and test images are not augmented.

## Models

### 1. Baseline CNN

A simple two-block convolutional network used as the reference model.

```text
Conv(1→16)
ReLU
MaxPool
Conv(16→32)
ReLU
MaxPool
Flatten
Linear(1568→64)
ReLU
Linear(64→2)
```

No batch normalization or dropout is used.

### 2. Enhanced CNN

A deeper CNN with batch normalization, dropout, and adaptive average pooling.

```text
Conv(1→32) + BatchNorm + ReLU + MaxPool
Conv(32→64) + BatchNorm + ReLU + MaxPool
Conv(64→128) + BatchNorm + ReLU
AdaptiveAvgPool
Linear(128→64)
ReLU
Dropout(0.5)
Linear(64→2)
```

### 3. ResNet-18

ImageNet-pretrained ResNet-18.

Training strategy:

- freeze the full pretrained network initially;
- unfreeze `layer4`;
- replace the final classifier;
- use dropout before the binary classifier;
- fine-tune with a lower learning rate.

### 4. DenseNet-121

ImageNet-pretrained DenseNet-121.

Training strategy:

- freeze the pretrained backbone;
- unfreeze `denseblock4`;
- replace the classifier;
- use dropout before the final classification layer;
- fine-tune with a lower learning rate.

## Training configuration

| Parameter | CNN models | Pretrained models |
|---|---:|---:|
| Optimizer | Adam | Adam |
| Learning rate | 1e-3 | 1e-4 |
| Batch size | 64 | 64 |
| Maximum epochs | 20 | 20 |
| Early stopping patience | 5 | 5 |
| Scheduler | ReduceLROnPlateau | ReduceLROnPlateau |
| Scheduler factor | 0.5 | 0.5 |
| Scheduler patience | 2 | 2 |

The best checkpoint is selected by minimum validation loss.

## Reported course run

The following values come from the completed course presentation run. They are retained as a record of that specific experiment and may differ when the code is rerun.

| Model | Accuracy | Precision | Recall | F1 | AUC |
|---|---:|---:|---:|---:|---:|
| Baseline CNN | 0.8494 | 0.8071 | 0.9974 | 0.8922 | 0.9393 |
| Enhanced CNN | 0.8446 | 0.8021 | 0.9974 | 0.8891 | 0.9694 |
| **ResNet-18** | **0.8702** | **0.8308** | 0.9949 | **0.9055** | **0.9759** |
| DenseNet-121 | 0.8253 | 0.7850 | 0.9923 | 0.8766 | 0.9553 |

In that run, **ResNet-18 achieved the strongest overall test performance**, with the highest accuracy, F1-score, and AUC.

All four models showed very high pneumonia recall. The main differences were in correctly identifying normal cases, which is reflected in the differences in precision and overall accuracy.

### Reported training times

| Model | Time |
|---|---:|
| Baseline CNN | 35 s |
| Enhanced CNN | 30 s |
| ResNet-18 | 152 s |
| DenseNet-121 | 343 s |

These timings are hardware-dependent.

## Outputs generated by the script

When the script is executed, it saves:

```text
outputs/
├── contoh_data.png
├── distribusi_kelas.png
├── confusion_matrix_all.png
├── training_curves.png
└── roc_curve.png
```

The current-run metric table is written to:

```text
results/model_comparison_current_run.csv
```

Model weights are written to:

```text
models/
├── baseline_cnn.pth
├── enhanced_cnn.pth
├── resnet18_pneumonia.pth
└── densenet121_pneumonia.pth
```

Large model weights are excluded from Git version control by default.

## Running the project

Install dependencies:

```bash
pip install -r requirements.txt
```

Run:

```bash
python pneumonia_classification.py
```

A CUDA-capable GPU is strongly recommended for the transfer-learning experiments.

## Evaluation metrics

The project reports:

- accuracy;
- precision;
- recall;
- F1-score;
- ROC AUC;
- classification report;
- confusion matrix;
- ROC curves;
- training and validation loss curves;
- training and validation accuracy curves.

For this binary task, pneumonia is treated as the positive class.

## Reproducibility

The script sets:

```text
SEED = 42
```

for:

- Python `random`;
- NumPy;
- PyTorch CPU;
- PyTorch CUDA.

Exact deep learning results may still vary across hardware, CUDA versions, cuDNN behavior, package versions, and nondeterministic kernels.

## Limitations

This experiment has several important limitations:

- PneumoniaMNIST uses 28×28 images, so substantial clinical image detail is absent.
- The reported comparison is based on one experimental run.
- The training distribution is imbalanced.
- The pretrained models receive upsampled 28×28 images rather than native-resolution radiographs.
- Grayscale images are converted to three channels by replication.
- Only late-stage blocks are unfrozen for ResNet-18 and DenseNet-121.
- No repeated-seed analysis or confidence intervals are included.
- No external clinical validation is performed.
- The benchmark should not be interpreted as evidence of clinical diagnostic performance.

## Potential improvements

Reasonable extensions include:

- repeated runs across multiple seeds;
- confidence intervals or bootstrap uncertainty;
- class-weighted loss or sampling strategies;
- threshold optimization on the validation set;
- calibration analysis;
- staged unfreezing;
- full fine-tuning comparisons;
- resolution sensitivity analysis;
- external validation on clinically representative radiograph datasets;
- Grad-CAM or other explainability analysis.

## Course context

This project was prepared for coursework in Computer Vision / Deep Learning.

## Author

**Muhana Fawwazy Ilyas, MD**  
ORCID: `0000-0002-0176-9773`  
GitHub: `muhanailyas`

## Citation

Citation metadata are available in `CITATION.cff`.

## License

MIT License.

Dataset use remains subject to the terms of MedMNIST and the underlying source data.
