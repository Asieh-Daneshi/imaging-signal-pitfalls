# 28 - Oversampling before the split

When one class is rare, a common fix is to copy the rare cases until the classes are balanced. If that is done before the data are split into training and test parts, copies of the same case land on both sides. A flexible model then recognises cases it has already seen, and the test score says nothing about new data.

Here the features are pure noise and carry no information about the label (400 cases, 40 positive, 20 features, true AUC 0.5). A random forest is trained and evaluated in two ways:

- **oversample before split**: positives are copied until both classes have the same size, then the data are split 70/30
- **oversample training part only**: the data are split first, and only the training part is oversampled; the test part stays untouched

The data are synthetic.

## Result (from the script, 100 runs)

| Procedure | Test AUC, mean (2.5 to 97.5 % range) | Positive test cases with an exact copy in training |
|---|---|---|
| Oversample before split | 0.999 (0.987 to 1.000) | 99.9 % |
| Oversample training part only | 0.508 (0.332 to 0.660) | 0.0 % |

What to notice:

- With no signal at all, the leaky procedure reports an AUC of 0.999. The correct one reports 0.508, which is what the data deserve.
- The leak is not subtle: almost every positive test case has an exact copy in the training data.
- The same applies to any resampling that creates or copies cases (random oversampling, augmentation, interpolated samples such as SMOTE): split first, resample only the training part, and keep the test part in its original class balance.
- For repeated measures (several images or windows per patient), split by subject as well; see experiments 06 and 20.

## Run

```bash
python oversampling_leakage.py
```
