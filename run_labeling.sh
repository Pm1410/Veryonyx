#!/bin/bash
set -e

echo "Generating labels..."
python3 Neuronova/labeling/label_all_features.py --jobs -1 --base-path Neuronova/data
