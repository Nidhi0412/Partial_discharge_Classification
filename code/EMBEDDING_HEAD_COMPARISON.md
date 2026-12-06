# Embedding head comparison

Run from the project directory in the same Python environment as the training pipeline.

```powershell
python code/compare_embedding_heads.py --verify-only
python code/compare_embedding_heads.py --output-dir analysis/embedding_head_comparison --robustness-repeats 10
```

The comparison uses the completed final VGG16 and corrected ResNet50 fits, with each run's image preprocessing and global average pooling layer. The script verifies the split CSV, original image bytes and checkpoint hashes. The replacement heads fit on all development images for the clean comparison. Each head uses the same L2-normalized embedding for a given image. The locked holdout supplies evaluation images only. Both checkpoint selection and tuning of head settings should stay independent of this holdout. Treat further changes based on these results as exploratory.

The gnostic head adapts MAGNET's documented fidelity function to class-centroid estimation. Within each class, start from the mean. Fix the scale to the median positive Euclidean residual from the initial mean. Recompute each prototype using weights `sech(2 * residual / scale)`, iterating to numerical tolerance or 200 updates. This is a custom classifier inspired by the [MAGNET fidelity function](https://docs.machinegnostics.com/latest/magnet/activations/). The ordinary centroid and geometric median use the same Euclidean scoring rule. SVM uses the RBF kernel and random forest uses 300 trees. SVM and prototype scores are sigmoid-transformed margins used with a 0.5 threshold and the existing recording-level mean aggregation. They are uncalibrated.

The optional robustness experiment samples 5, 10 and 25 development recordings per class, includes their images, and flips the labels of 0%, 20% or 40% of sampled recordings within each class. Heads share each sample and corruption. The held-out labels remain clean. Error bars show standard deviation across repeated head fits. The fine-tuned encoders previously saw development data, so this experiment measures **head-stage** label scarcity and corruption conditional on those encoders.

`holdout_summary.csv` reports image- and recording-level accuracy, macro-F1 and ROC AUC. Each backbone directory holds PNG and PDF comparison figures, original CNN figures, per-head predictions and plots, and provenance. With robustness enabled, it also contains the individual repeat scores and label-noise figures.
