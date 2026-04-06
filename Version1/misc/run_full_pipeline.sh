#!/bin/bash

# Complete end-to-end pipeline for toothbrush detection training

set -e  # Exit on error

echo "========================================================================"
echo "TOOTHBRUSH DETECTION - COMPLETE TRAINING PIPELINE"
echo "========================================================================"
echo ""

# Configuration
CONSOLIDATED_DIR="data/consolidated"
AUGMENTED_DIR="data/augmented"
DATASET_DIR="data/dataset"
AUGMENTATIONS_PER_IMAGE=5
BATCH_SIZE=16
EPOCHS=100
LEARNING_RATE=1e-3

# ============================================================================
# STEP 1: CONSOLIDATE DATASETS
# ============================================================================
echo "STEP 1/5: Consolidating datasets from multiple sources..."
echo "------------------------------------------------------------------------"

python preprocessing/dataset_manager.py --output $CONSOLIDATED_DIR

if [ $? -ne 0 ]; then
    echo "ERROR: Dataset consolidation failed"
    exit 1
fi

echo "✓ Consolidation complete"
echo ""

# ============================================================================
# STEP 2: AUGMENT DATA
# ============================================================================
echo "STEP 2/5: Augmenting dataset..."
echo "------------------------------------------------------------------------"

python preprocessing/augmentation.py \
    --images $CONSOLIDATED_DIR/images \
    --annotations $CONSOLIDATED_DIR/labels \
    --output $AUGMENTED_DIR \
    --count $AUGMENTATIONS_PER_IMAGE

if [ $? -ne 0 ]; then
    echo "ERROR: Augmentation failed"
    exit 1
fi

echo "✓ Augmentation complete"
echo ""

# ============================================================================
# STEP 3: SPLIT DATASET
# ============================================================================
echo "STEP 3/5: Splitting into train/val/test sets..."
echo "------------------------------------------------------------------------"

python preprocessing/split_dataset.py \
    --images $AUGMENTED_DIR/images \
    --annotations $AUGMENTED_DIR/labels \
    --output $DATASET_DIR \
    --train_ratio 0.7 \
    --val_ratio 0.15 \
    --test_ratio 0.15

if [ $? -ne 0 ]; then
    echo "ERROR: Dataset split failed"
    exit 1
fi

echo "✓ Split complete"
echo ""

# ============================================================================
# STEP 4: TRAIN MODEL
# ============================================================================
echo "STEP 4/5: Training model..."
echo "------------------------------------------------------------------------"

python models/train.py \
    --train_images $DATASET_DIR/train/images \
    --train_annotations $DATASET_DIR/train/labels \
    --val_images $DATASET_DIR/val/images \
    --val_annotations $DATASET_DIR/val/labels \
    --batch_size $BATCH_SIZE \
    --epochs $EPOCHS \
    --lr $LEARNING_RATE \
    --checkpoint_dir models/checkpoints \
    --log_dir runs/training

if [ $? -ne 0 ]; then
    echo "ERROR: Training failed"
    exit 1
fi

echo "✓ Training complete"
echo ""

# ============================================================================
# STEP 5: EVALUATE MODEL
# ============================================================================
echo "STEP 5/5: Evaluating model on test set..."
echo "------------------------------------------------------------------------"

python models/evaluate.py \
    --test_images $DATASET_DIR/test/images \
    --test_annotations $DATASET_DIR/test/labels \
    --checkpoint models/checkpoints/best_model.pth \
    --batch_size $BATCH_SIZE

if [ $? -ne 0 ]; then
    echo "ERROR: Evaluation failed"
    exit 1
fi

echo "✓ Evaluation complete"
echo ""

# ============================================================================
# DONE
# ============================================================================
echo "========================================================================"
echo "PIPELINE COMPLETE!"
echo "========================================================================"
echo ""
echo "Results:"
echo "  - Consolidated dataset:  $CONSOLIDATED_DIR"
echo "  - Augmented dataset:     $AUGMENTED_DIR"
echo "  - Train/val/test split:  $DATASET_DIR"
echo "  - Model checkpoints:     models/checkpoints/"
echo "  - Training logs:         runs/training/"
echo "  - Evaluation results:    models/checkpoints/evaluation_results.json"
echo ""
echo "Next steps:"
echo "  - View training logs: tensorboard --logdir=runs/training"
echo "  - Use model for inference: See Phase 3 tracking system"
echo ""
echo "========================================================================"