"""Figure 1 paper reconstruction; ambiguous details recorded in README."""
import torch
from torch import nn

class Residual(nn.Module):
    def __init__(self,channels_in,channels_out):
        super().__init__()
        self.body=nn.Sequential(nn.Conv2d(channels_in,channels_out,3,stride=2,padding=1,bias=False),nn.BatchNorm2d(channels_out),nn.LeakyReLU(.1,inplace=True),
            nn.Conv2d(channels_out,channels_out,3,padding=1,bias=False),nn.BatchNorm2d(channels_out),nn.LeakyReLU(.1,inplace=True),
            nn.Conv2d(channels_out,channels_out,1,bias=False),nn.BatchNorm2d(channels_out))
        self.skip=nn.Sequential(nn.Conv2d(channels_in,channels_out,1,stride=2,bias=False),nn.BatchNorm2d(channels_out))
        self.activation=nn.LeakyReLU(.1,inplace=True)
    def forward(self,x):return self.activation(self.body(x)+self.skip(x))

class PaperDetector(nn.Module):
    def __init__(self,classes=4):
        super().__init__()
        self.network=nn.Sequential(nn.Conv2d(1,64,3,padding=1,bias=False),nn.BatchNorm2d(64),nn.LeakyReLU(.1,inplace=True),nn.MaxPool2d(2),
            Residual(64,64),Residual(64,128),Residual(128,256),Residual(256,512),
            nn.Conv2d(512,1024,3,stride=2,padding=1,bias=False),nn.BatchNorm2d(1024),nn.LeakyReLU(.1,inplace=True),
            nn.Conv2d(1024,2048,3,stride=2,padding=1,bias=False),nn.BatchNorm2d(2048),nn.LeakyReLU(.1,inplace=True),
            nn.ConvTranspose2d(2048,2048,3,stride=2,padding=1,output_padding=1,bias=False),nn.BatchNorm2d(2048),nn.LeakyReLU(.1,inplace=True),
            nn.ConvTranspose2d(2048,2048,3,stride=2,padding=1,output_padding=1,bias=False),nn.BatchNorm2d(2048),nn.LeakyReLU(.1,inplace=True),
            nn.Conv2d(2048,classes+5,2))
        self.classes=classes
    def forward(self,x):
        y=self.network(x).sigmoid()
        if y.shape[-2:]!=(15,15):raise RuntimeError(f'Unexpected prediction grid: {y.shape}')
        return y.permute(0,2,3,1)
