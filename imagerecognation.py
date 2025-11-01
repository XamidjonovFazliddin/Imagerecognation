import torch
from torchvision import datasets , transforms
from torch.utils.data import DataLoader
import torch.nn as nn
import matplotlib.pyplot as plt

transforms = transforms.Compose(
    [transforms.ToTensor(), transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5))]
)


train_data = datasets.CIFAR10(
    root="data", train=True, download=True, transform=transforms
)
test_data = datasets.CIFAR10(
    root="data", train=False, download=True, transform=transforms
)

target_names = test_data.classes
print(target_names)

test_image = test_data[1][0]
test_label = test_data[1][1]

plt.imshow(test_image.permute(1, 2, 0))
plt.title(target_names[test_label])
plt.show()

train_dataloader = DataLoader(train_data, batch_size=64, shuffle=True)
test_dataloader = DataLoader(test_data, batch_size=64, shuffle=False)

import torch
import torch.nn as nn

class ImageRecog(nn.Module):
    def __init__(self):
        super().__init__()
        self.cnns = nn.Sequential(
            nn.Conv2d(in_channels=3, out_channels=16, kernel_size=3),  # -> (16, 30, 30)
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3),  # -> (32, 8, 8)
            nn.ReLU(),
            nn.MaxPool2d(kernel_size=2),  # -> (32, 4, 4)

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
    
model = ImageRecog()

test_image = torch.rand(1, 3, 32, 32)

loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)

device = "cuda" if torch.cuda.is_available() else "cpu"
model = model.to(device)

def train(dataloader, model, loss_fn, optimizer):
    size = len(dataloader.dataset)
    model.train()

    for batch, (X, y) in enumerate(dataloader):
        X, y = X.to(device), y.to(device)

        pred = model(X)
        
        loss = loss_fn(pred, y)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        if batch % 100 == 0:
            loss, current = loss.item(), (batch + 1) * len(X)
            print(f"loss: {loss:>7f}  [{current:>5d}/{size:>5d}]")
        
def test(dataloader, model, loss_fn):
    size = len(dataloader.dataset)
    num_batches = len(dataloader)
    model.eval()
    test_loss, correct = 0, 0
    with torch.no_grad():
        for X, y in dataloader:
            X, y = X.to(device), y.to(device)
            pred = model(X)
            test_loss += loss_fn(pred, y).item()
            correct += (pred.argmax(1) == y).type(torch.float).sum().item()

    test_loss /= num_batches
    correct /= size

    print(f"Test Error: \n Accuracy: {(100*correct):>0.1f}%, Avg loss: {test_loss:>8f} \n")

for epoch in range(10):
    print(f"Epoch {epoch+1}\n-------------------------------")
    train(train_dataloader, model, loss_fn, optimizer)
    test(test_dataloader, model, loss_fn)
print("Done!")

test_image = test_data[1][0]
test_label = test_data[1][1]
test_image_test = test_image.unsqueeze(0).to(device)
label = model(test_image_test).argmax(1)
plt.imshow(test_image.permute(1, 2, 0))
plt.title(f"actual: {target_names[test_label]} Label: {target_names[label[0]]}")
plt.show()

torch.save(model.state_dict(), "cnn_cifar10.pth")
print("✅ Model saqlandi: cnn_cifar10.pth")





