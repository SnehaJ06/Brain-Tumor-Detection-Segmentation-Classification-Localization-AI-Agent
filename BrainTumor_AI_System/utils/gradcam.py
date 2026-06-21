import torch
import numpy as np
import cv2

class GradCAM:
    def __init__(self, model, target_layer):
        self.model = model
        self.target_layer = target_layer
        self.gradients = None

        target_layer.register_backward_hook(self.backward_hook)

    def backward_hook(self, module, grad_input, grad_output):
        self.gradients = grad_output[0]

    def generate(self, input_tensor):

        output = self.model(input_tensor)
        class_idx = torch.argmax(output)

        self.model.zero_grad()
        output[0, class_idx].backward()

        grads = self.gradients  # shape: (B, tokens, features)

        # Take mean across features
        cam = grads.mean(dim=-1).squeeze()

        cam = cam.detach().cpu().numpy()

        # Normalize
        cam = np.maximum(cam, 0)
        cam = cam / (cam.max() + 1e-8)

        # Resize to image
        cam = cv2.resize(cam, (224,224))

        return cam