"""Causal residual Temporal Convolutional Network for sequence RUL regression."""
import torch
from torch import nn
from torch.nn.utils import weight_norm

class CausalConv1d(nn.Module):
    """Left-padded convolution; output at t only depends on inputs <= t."""
    def __init__(self,in_channels,out_channels,kernel_size,dilation=1):
        super().__init__(); self.left_padding=(kernel_size-1)*dilation
        self.conv=weight_norm(nn.Conv1d(in_channels,out_channels,kernel_size,dilation=dilation,padding=0))
    def forward(self,x):
        return self.conv(nn.functional.pad(x,(self.left_padding,0)))

class TCNResidualBlock(nn.Module):
    def __init__(self,in_channels,out_channels,kernel_size,dilation,dropout):
        super().__init__()
        self.net=nn.Sequential(CausalConv1d(in_channels,out_channels,kernel_size,dilation),nn.ReLU(),nn.Dropout(dropout),
                              CausalConv1d(out_channels,out_channels,kernel_size,dilation),nn.ReLU(),nn.Dropout(dropout))
        self.skip=nn.Identity() if in_channels==out_channels else nn.Conv1d(in_channels,out_channels,1)
        self.activation=nn.ReLU()
    def forward(self,x): return self.activation(self.net(x)+self.skip(x))

class TCNRegressor(nn.Module):
    def __init__(self,input_size=18,hidden_channels=32,num_levels=4,kernel_size=3,dropout=.2):
        super().__init__()
        if min(input_size,hidden_channels,num_levels,kernel_size)<1 or not 0<=dropout<1: raise ValueError('Invalid TCN dimensions or dropout')
        layers=[]; channels=input_size
        for level in range(num_levels):
            layers.append(TCNResidualBlock(channels,hidden_channels,kernel_size,2**level,dropout)); channels=hidden_channels
        self.network=nn.Sequential(*layers); self.head=nn.Linear(hidden_channels,1); self.input_size=input_size
    def forward(self,x):
        if x.ndim!=3 or x.shape[-1]!=self.input_size: raise ValueError(f'Expected (batch,time,{self.input_size}) input')
        y=self.network(x.transpose(1,2)); return self.head(y[:,:,-1]).squeeze(-1)
