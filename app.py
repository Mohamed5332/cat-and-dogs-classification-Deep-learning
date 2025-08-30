import streamlit as st
import torch
import torch.nn as nn
import torchvision.transforms as transforms
from PIL import Image

class CNN(nn.Module):
    def __init__(self):
        super(CNN, self).__init__()
        self.conv1 = nn.Conv2d(in_channels = 3 , out_channels = 16 , kernel_size = 3 , stride = 1 , padding = 'same')  # padding = 1 
        self.conv2 = nn.Conv2d(in_channels = 16 , out_channels = 32 , kernel_size = 3 , stride = 1 , padding = 'same') 
        self.conv3 = nn.Conv2d(in_channels = 32 , out_channels = 64 ,  kernel_size = 3 , stride = 1 , padding = 'same')
        self.conv4 = nn.Conv2d(in_channels = 64 , out_channels = 128 ,  kernel_size = 3 , stride = 1 , padding = 'same')
        self.maxpool = nn.MaxPool2d(kernel_size = 2 , stride = 2) # (height / 2) and (width / 2)
        self.activation = nn.ReLU()
        self.adaptivepool = nn.AdaptiveAvgPool2d(output_size = 1)
        self.drop = nn.Dropout2d(p = 0.3)
        self.conv1x1 = nn.Conv2d(in_channels=128 , out_channels = 2 , kernel_size = 1 )
        self.batch_normalization1 = nn.BatchNorm2d(num_features = 16)
        self.batch_normalization2 = nn.BatchNorm2d(num_features = 32)
        self.batch_normalization3 = nn.BatchNorm2d(num_features = 64)
        self.batch_normalization4 = nn.BatchNorm2d(num_features = 128)

    def forward(self, x):
        x = self.conv1(x)
        x = self.batch_normalization1(x)
        x = self.activation(x)  
        x = self.maxpool(x) # 16 x 64 x 64 

        x = self.conv2(x)
        x = self.batch_normalization2(x)
        x = self.activation(x)
        x = self.maxpool(x) #32 x 32 x 32

        x = self.conv3(x)
        x = self.batch_normalization3(x)
        x = self.activation(x)
        x = self.maxpool(x) # 64 x 16 x 16

        x = self.conv4(x)
        x = self.batch_normalization4(x)
        x = self.activation(x)
        x = self.drop(x)
        x = self.maxpool(x) # 128 x 8 x 8 
        # bottle neck ya dawly 
        x = self.conv1x1(x)
        x = self.adaptivepool(x)
        x = x.flatten(1) 
        return x 
    
device = 'cuda' if torch.cuda.is_available() else 'cpu'
model = CNN().to(device)
model.load_state_dict(torch.load("model_augmented.pth", map_location=device))
model.eval() # imp to avoid dropout and batch normalization in inference....

transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.Grayscale(num_output_channels=3),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.4608]*3, std=[0.2190]*3)
])

st.title("🐱🐶 Cat vs Dog Classifier")

uploaded_file = st.file_uploader("Upload an image...", type=["jpg", "jpeg", "png"])

if uploaded_file is not None:
    image = Image.open(uploaded_file)
    st.image(image, use_container_width=True)

    img = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(img)
        probs = torch.softmax(outputs, dim=1)
        pred_class = torch.argmax(probs, dim=1).item()
        classes = ["Cat", "Dog"]

    st.write(f"### Prediction: **{classes[pred_class]}** 🐾")
    st.write(f"Confidence: {100*probs[0][pred_class]:.2f}%")