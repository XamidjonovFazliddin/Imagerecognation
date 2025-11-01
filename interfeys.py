import torch
import torch.nn as nn
import gradio as gr
from torchvision import transforms
from PIL import Image

class ImageRecog(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnns = nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
        )
        self.flatten = nn.Flatten()
        self.fnn = nn.Sequential(
            nn.Linear(in_features=32 * 6 * 6, out_features=256),
            nn.ReLU(),
            nn.Linear(in_features=256, out_features=10)
        )

    def forward(self, x):
        x = self.cnns(x)
        x = self.flatten(x)
        x = self.fnn(x)
        return x

device = "cuda" if torch.cuda.is_available() else "cpu"
model = ImageRecog()
model.load_state_dict(torch.load("cnn_cifar10.pth", map_location=device))
model.to(device)
model.eval()

classes = ['airplane', 'automobile', 'bird', 'cat', 'deer',
           'dog', 'frog', 'horse', 'ship', 'truck']

transform = transforms.Compose([
    transforms.Resize((32, 32)),
    transforms.ToTensor(),
    transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))
])

def predict(image):
    image = transform(image).unsqueeze(0).to(device)
    with torch.no_grad():
        output = model(image)
        _, predicted = torch.max(output, 1)
        class_name = classes[predicted.item()]
    return class_name

iface = gr.Interface(
    fn=predict,
    inputs=gr.Image(type="pil"),
    outputs="text",
    title="🧠 CIFAR-10 Tasvirni Tanish Modeli",
    description="Rasm yuklang va model u nimani ifodalashini aytadi."
)

iface.launch()
