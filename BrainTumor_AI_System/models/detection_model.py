import torch
from torchvision import transforms
from efficientnet_pytorch import EfficientNet

model = EfficientNet.from_pretrained("efficientnet-b3", num_classes=2)
model.load_state_dict(torch.load("weights/detector.pth"))
model.eval()

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor()
])

def detect_tumor(images):
    with torch.no_grad():
        for img in images:
            x = transform(img).unsqueeze(0)
            out = model(x)
            if torch.argmax(out) == 1:
                return True
    return False
