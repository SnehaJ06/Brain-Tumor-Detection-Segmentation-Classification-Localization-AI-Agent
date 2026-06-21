import torch
from torchvision import transforms
from timm import create_model

model = create_model("vit_base_patch16_224", pretrained=True, num_classes=3)
model.load_state_dict(torch.load("weights/classifier_vit.pth"))
model.eval()

classes = ["glioma", "meningioma", "pituitary"]

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor()
])

def classify_tumor(images):
    with torch.no_grad():
        x = transform(images[0]).unsqueeze(0)
        out = model(x)
        return classes[torch.argmax(out)]
