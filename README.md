# Tredence AI Engineering Intern – Case Study Submission

## Files

| File | Description |
|------|-------------|
| `prunable_net.py` | Complete solution: `PrunableLinear`, network, training loop, evaluation |
| `REPORT.md`       | Written analysis – L1 sparsity theory, results table, gate distribution notes |
| `requirements.txt`| Python dependencies |

## Quick Start

```bash
pip install -r requirements.txt
python prunable_net.py
```

>  

## What it does

Trains a feed-forward network on CIFAR-10 where every weight has a learnable
sigmoid gate. An L1 sparsity penalty drives most gates to zero, pruning the
network dynamically during training. Three λ values are swept automatically and
a summary table + gate distribution plot are produced.
