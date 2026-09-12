# Dataset Directory

## Structure

Organize your waste images into folders, one folder per waste category.

### Option A: Train + Validation split (recommended)

```
dataset/
├── train/
│   ├── plastic/      ← put plastic images here (e.g., 100+ images)
│   ├── paper/        ← put paper images here
│   ├── glass/        ← put glass images here
│   ├── metal/        ← put metal images here
│   ├── organic/      ← put organic waste images here
│   ├── cardboard/    ← put cardboard images here
│   └── e_waste/      ← put e-waste images here
│
└── validation/
    ├── plastic/      ← put ~20-30 validation images here
    ├── paper/
    ├── glass/
    ├── metal/
    ├── organic/
    ├── cardboard/
    └── e_waste/
```

### Option B: Train only (automatic split)

If you only have a `train/` directory, the training script will automatically
hold out 20% of the training images for validation.

```
dataset/
└── train/
    ├── plastic/
    ├── paper/
    ├── glass/
    ├── metal/
    ├── organic/
    ├── cardboard/
    └── e_waste/
```

## Image Requirements

- **Format**: JPG, JPEG, or PNG
- **Minimum recommended**: 100+ images per category for decent results
- **More images = better accuracy**: 300-500+ per category is ideal
- **Variety**: Include different angles, lighting, and backgrounds

## Where to Get a Dataset

1. **Garbage Classification Dataset on Kaggle**:
   https://www.kaggle.com/datasets/mostafaabla/garbage-classification

2. **TrashNet Dataset**:
   https://github.com/garythung/trashnet

3. **Google Dataset Search**: https://datasetsearch.research.google.com/

4. **Take your own photos**: Use your phone to photograph waste items
   from multiple angles.

## After Adding Images

Once you've placed your images in the correct folders, run:

```bash
python train_model.py
```

This will train the model and save it to `model/waste_model.keras`.
