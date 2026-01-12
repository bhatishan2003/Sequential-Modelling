# Sequential Modeling: RNN vs Linear Networks

This repository demonstrates how to **model sequential (time-series) data using two different approaches in PyTorch**:

- **Recurrent Neural Networks (RNNs)**
- **Linear (Feedforward) Networks using fixed-length windows**

The goal is to **compare learning behavior, and performance** when modeling temporal data.

---

## 📦 Installation

### Install Dependencies

Ensure Python 3.8+ is installed, then run:

```bash
pip install -r requirements.txt
```

## Results

After training we get following plot representing loss reduction with increase in epochs.

![Plot of Epoch vs Loss](loss_comparison.png)
