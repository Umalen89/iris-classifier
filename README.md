\# Iris Classifier (Decision Tree)



\## Overview

End-to-end ML example for AI Fundamentals course assessment. -> builds a decision-tree classifier on the classic Iris dataset using scikit-learn.



\## Quick Start



\### Prerequisites

Make sure you have Anaconda or Miniconda installed on your machine.



\### Environment Setup \& Execution

```bash

\# Clone the repository

git clone \[https://github.com/Umalen89/iris-classifier.git](https://github.com/Umalen89/iris-classifier.git)

cd iris-classifier



\# Recreate and activate the Conda environment

conda env create -f environment.yml

conda activate iris-classifier



\# Run the training script

python src/train.py --test-size 0.2 --random-state 42

