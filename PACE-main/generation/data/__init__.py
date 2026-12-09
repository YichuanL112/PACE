"""Dataset loaders. ``DATASETS`` maps every accepted ``--dataset`` name to its class."""

from generation.data.amazon import AmazonBeautyDataset, AmazonReviewsDataset
from generation.data.sequence_dataset import SequenceDataset
from generation.data.yelp import YelpDataset

DATASETS = {
    "AmazonReviews2014": AmazonReviewsDataset,
    "AmazonBeauty": AmazonBeautyDataset,
    "beauty": AmazonBeautyDataset,
    "Beauty": AmazonBeautyDataset,
    "Yelp": YelpDataset,
    "yelp": YelpDataset,
}

# Dataset name -> config file under generation/configs/datasets/.
DATASET_CONFIGS = {
    name: ("yelp" if cls is YelpDataset else "amazon") for name, cls in DATASETS.items()
}

__all__ = [
    "AmazonBeautyDataset",
    "AmazonReviewsDataset",
    "DATASETS",
    "DATASET_CONFIGS",
    "SequenceDataset",
    "YelpDataset",
]
