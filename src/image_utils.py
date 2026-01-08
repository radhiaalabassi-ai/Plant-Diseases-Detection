from torchvision import transforms
from PIL import Image
from . import config

def process_image(image_file):
    transform = transforms.Compose([
        transforms.Resize(config.IMG_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=config.MEAN, std=config.STD)
    ])
    
    image = Image.open(image_file).convert("RGB")
    image_tensor = transform(image)
    image_batch = image_tensor.unsqueeze(0)
    
    return image_batch.to(config.DEVICE)