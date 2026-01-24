# Linear network vs Recurrent network

In this project we investigate sequential modelling with recurrent networks as well as linear networks with fixed window length to understand the effect on generality as well as performance on test metrics:

---

## Installation

Ensure Python 3.8+ is installed, then run:

```bash
pip install -r requirements.txt
```

## Usage

```bash
python main.py --epochs 100
```

```bash
Training RNN model
RNN | Epoch [1/100] Loss: 0.025288
RNN | Epoch [2/100] Loss: 0.014169
RNN | Epoch [3/100] Loss: 0.012968
RNN | Epoch [4/100] Loss: 0.012428
RNN | Epoch [5/100] Loss: 0.012345
RNN | Epoch [6/100] Loss: 0.012057
RNN | Epoch [7/100] Loss: 0.012042
RNN | Epoch [8/100] Loss: 0.012305
RNN | Epoch [9/100] Loss: 0.012345
RNN | Epoch [10/100] Loss: 0.012044
RNN | Epoch [11/100] Loss: 0.011995
RNN | Epoch [12/100] Loss: 0.012006
RNN | Epoch [13/100] Loss: 0.012144
```

## Results

After training we get following plot representing loss reduction with increase in epochs.

![Plot of Epoch vs Test Loss](test_loss_comparison.png)
![Plot of Epoch vs Train Loss](train_loss_comparison.png)

## Summary

- We observed better generalisation with RNN network.
- RNN will work for variable length.
