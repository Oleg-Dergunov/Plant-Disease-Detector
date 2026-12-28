"""
Turn a photo into the input of the model.

Training, evaluation and the web application all use this module, so the model
always sees photos prepared in the same way.
"""
from PIL import ImageOps
from torchvision import transforms

# MobileNetV3 was pre-trained on ImageNet photos normalised with these values
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]
IMAGE_SIZE = 224


def to_upright_rgb(image):
    """Turn a phone photo the right way up (EXIF) and convert it to RGB."""
    return ImageOps.exif_transpose(image).convert("RGB")


_to_normalised_tensor = [
    transforms.ToTensor(),
    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
]

# For validation, testing and the application: always the same result
eval_transform = transforms.Compose([
    to_upright_rgb,
    transforms.Resize(256),
    transforms.CenterCrop(IMAGE_SIZE),
    *_to_normalised_tensor,
])

# For training only: small random changes, so the model sees more variety.
# Hue is not changed, because leaf colour is a symptom of disease.
train_transform = transforms.Compose([
    to_upright_rgb,
    transforms.RandomRotation(20),
    transforms.RandomResizedCrop(IMAGE_SIZE, scale=(0.6, 1.0)),
    transforms.RandomHorizontalFlip(),
    transforms.RandomVerticalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    *_to_normalised_tensor,
])
