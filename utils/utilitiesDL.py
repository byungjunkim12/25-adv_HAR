import torch
import torch.nn as nn
import torch.nn.functional as F

class VarLSTMNet(nn.Module):
    def __init__(self,\
                nClasses,\
                input_size,\
                bidirectional,\
                hidden_size,\
                num_layers,\
                device):
        
        super(VarLSTMNet, self).__init__()
        self.nClasses = nClasses #number of classes
        self.num_layers = num_layers #number of layers
        self.input_size = input_size #input size
        self.bidirectional = bidirectional #flag indicating whether LSTM is bidirectional
        self.hidden_size = hidden_size #hidden state
        self.device = device

        self.lstm = nn.LSTM(input_size=input_size,\
                        hidden_size=hidden_size,\
                        num_layers=num_layers,\
                        batch_first=True,
                        bidirectional=bidirectional,\
                        device=self.device) #lstm
        if bidirectional:
            self.fc = nn.Linear(2*hidden_size, nClasses, device=self.device) #fully connected last layer
        else:
            self.fc = nn.Linear(hidden_size, nClasses, device=self.device) #fully connected last layer
        self.relu = nn.ReLU()
        self.softmax = nn.Softmax(dim=1)
    
    def forward(self,x):
        if self.bidirectional:
            h_0 = torch.zeros(2*self.num_layers, x.size(0), self.hidden_size).to(self.device) #hidden state
            c_0 = torch.zeros(2*self.num_layers, x.size(0), self.hidden_size).to(self.device) #internal state
        else:
            h_0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(self.device) #hidden state
            c_0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(self.device) #internal state
            
        # Propagate input through LSTM
        hi, (hn, _) = self.lstm(x, (h_0, c_0)) #lstm with input, hidden, and internal state
        if self.bidirectional:
            hn = hn.view(-1, 2*self.hidden_size) #reshaping the data for Dense layer next
        else:
            hn = hn.view(-1, self.hidden_size) #reshaping the data for Dense layer next
        # print(hn.shape)
        out = self.relu(hn)
        out = self.fc(out) #Final Output
        out = self.softmax(out)

        return out

class LSTMNet_BC(nn.Module):
    def __init__(self,\
                input_size,\
                output_size,\
                bidirectional,\
                hidden_size,\
                num_layers,\
                seq_length,\
                device):
        super(LSTMNet_BC, self).__init__()
        self.num_layers = num_layers #number of layers
        self.input_size = input_size #input size
        self.output_size = output_size #output size
        self.bidirectional = bidirectional #flag indicating whether LSTM is bidirectional
        self.hidden_size = hidden_size #hidden state
        self.seq_length = seq_length #sequence length
        self.device = device

        self.lstm = nn.LSTM(input_size=input_size,\
                            hidden_size=hidden_size,\
                            num_layers=num_layers,\
                            batch_first=True,\
                            bidirectional=bidirectional,\
                            device=self.device) #lstm
        if bidirectional:
            self.fc = nn.Linear(2*hidden_size*seq_length, output_size, device=self.device) #FC last layer
        else:
            self.fc = nn.Linear(hidden_size*seq_length, output_size, device=self.device) #FC last layer
        self.relu = nn.ReLU()

    def forward(self,x):
        if self.bidirectional:
            h_0 = torch.zeros(2*self.num_layers, x.size(0), self.hidden_size).to(self.device) #hidden state
            c_0 = torch.zeros(2*self.num_layers, x.size(0), self.hidden_size).to(self.device) #internal state
        else:
            h_0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(self.device) #hidden state
            c_0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(self.device) #internal state
            
        # Propagate input through LSTM
        hi, (hn, _) = self.lstm(x, (h_0, c_0)) #lstm with input, hidden, and internal state
        hi = hi.reshape(hi.shape[0], -1) #reshaping the data for Dense layer next

        out = self.relu(hi)
        out = self.fc(out) #Final Output
        return out

class LSTMNet(nn.Module):
    def __init__(self, nClasses, input_size, bidirectional, hidden_size, num_layers, seq_length, device):
        super(LSTMNet, self).__init__()
        self.nClasses = nClasses #number of classes
        self.num_layers = num_layers #number of layers
        self.input_size = input_size #input size
        self.bidirectional = bidirectional #flag indicating whether LSTM is bidirectional
        self.hidden_size = hidden_size #hidden state
        self.seq_length = seq_length #sequence length
        self.device = device

        self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size,
                          num_layers=num_layers, batch_first=True,
                          bidirectional=bidirectional, device=self.device) #lstm
        # self.fc_1 =  nn.Linear(hidden_size, 128) #fully connected 1
        if bidirectional:
            self.fc = nn.Linear(2*hidden_size*self.seq_length, nClasses, device=self.device) #fully connected last layer
        else:
            self.fc = nn.Linear(hidden_size*self.seq_length, nClasses, device=self.device) #fully connected last layer
        self.relu = nn.ReLU()
        self.softmax = nn.Softmax(dim=1)
    
    def forward(self,x):
        if self.bidirectional:
            h_0 = torch.zeros(2*self.num_layers, x.size(0), self.hidden_size).to(self.device) #hidden state
            c_0 = torch.zeros(2*self.num_layers, x.size(0), self.hidden_size).to(self.device) #internal state
        else:
            h_0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(self.device) #hidden state
            c_0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(self.device) #internal state
            
        # Propagate input through LSTM
        hi, (hn, _) = self.lstm(x, (h_0, c_0)) #lstm with input, hidden, and internal state
        # print(hi.shape, hn.shape)
        # hn = torch.permute(hn, (1, 0, 2))
        hi = hi.reshape(hi.shape[0], -1) #reshaping the data for Dense layer next

        out = self.relu(hi)

        out = self.fc(out) #Final Output
        out = self.softmax(out)

        return out

class LSTMNet_att(nn.Module):
    def __init__(self, nClasses, input_size, bidirectional, hidden_size, num_layers, seq_length, device):
        super(LSTMNet_att, self).__init__()
        self.nClasses = nClasses #number of classes
        self.num_layers = num_layers #number of layers
        self.input_size = input_size #input size
        self.bidirectional = bidirectional #flag indicating whether LSTM is bidirectional
        self.hidden_size = hidden_size #hidden state
        self.seq_length = seq_length #sequence length
        self.device = device

        self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size,
                          num_layers=num_layers, batch_first=True,
                          bidirectional=bidirectional, device=self.device) #lstm
        # self.attWeight = nn.Parameter(torch.nn.init.xavier_uniform_(torch.empty(2*hidden_size, 1)))
        # self.attBias = nn.Parameter(torch.zeros(1))
        self.attention_weights = nn.Linear(2*hidden_size if bidirectional else hidden_size, 
                                         hidden_size)
        self.attention_combine = nn.Linear(hidden_size, 1)

        self.fc = nn.Linear(2*hidden_size, nClasses, device=self.device)

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)
        self.layer_norm = nn.LayerNorm(2*hidden_size if bidirectional else hidden_size)
        self.softmax = nn.Softmax(dim=1)

    def attention(self, lstm_output):
        # lstm_output shape: (batch_size, seq_len, hidden_size)
        # Calculate attention scores
        att = self.attention_weights(lstm_output)
        att = torch.tanh(att)
        att = self.attention_combine(att)
        
        # Apply softmax to get attention weights
        att_weights = F.softmax(att, dim=1)
        
        # Apply attention weights to LSTM output
        attended_output = torch.sum(lstm_output * att_weights, dim=1)
        return attended_output, att_weights
    
    def forward(self,x):
        h_0 = torch.zeros(2*self.num_layers if self.bidirectional else self.num_layers, 
                         x.size(0), 
                         self.hidden_size).to(self.device)
        c_0 = torch.zeros(2*self.num_layers if self.bidirectional else self.num_layers, 
                         x.size(0), 
                         self.hidden_size).to(self.device)
            
        # Propagate input through LSTM
        hi, _ = self.lstm(x, (h_0, c_0)) #lstm with input, hidden, and internal state
        # hi = hi.permute(0, 2, 1) # (batch_size, hidden_size, seq_length)

        attended_output, _ = self.attention(hi)
        
        # Apply normalization and dropout
        attended_output = self.layer_norm(attended_output)
        attended_output = self.dropout(attended_output)
        
        # Final classification
        out = self.fc(attended_output)
        out = F.softmax(out, dim=1)

        return out
    

class LSTMNet_STC(nn.Module):
    def __init__(self, nClasses, input_size, bidirectional, hidden_size, num_layers, seq_length, device):
        super(LSTMNet_STC, self).__init__()
        self.nClasses = nClasses #number of classes
        self.num_layers = num_layers #number of layers
        self.input_size = input_size #input size
        self.bidirectional = bidirectional #flag indicating whether LSTM is bidirectional
        self.hidden_size = hidden_size #hidden state
        self.seq_length = seq_length #sequence length
        self.device = device

        self.conv2d_1 = nn.Conv2d(in_channels=1, out_channels=32, kernel_size=(2, 2), stride=2, padding=(0,0))
        self.DSConv_1 = nn.Sequential(
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=(2, 2), stride=1, padding='same'),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels=64, out_channels=64, kernel_size=(2, 2), stride=2, padding=(0,1)),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True)
        )
        self.DSConv_2 = nn.Sequential(
            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=(2, 2), stride=1, padding='same'),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels=128, out_channels=128, kernel_size=(2, 2), stride=2, padding=(0,1)),
            nn.BatchNorm2d(128),
            nn.ReLU(inplace=True)
        )
        self.DSConv_3 = nn.Sequential(
            nn.Conv2d(in_channels=128, out_channels=512, kernel_size=(2, 2), stride=1, padding='same'),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True),
            nn.Conv2d(in_channels=512, out_channels=512, kernel_size=(2, 2), stride=2, padding=(0,0)),
            nn.BatchNorm2d(512),
            nn.ReLU(inplace=True)
        )

        self.lstm = nn.LSTM(input_size=input_size, hidden_size=hidden_size,
                          num_layers=num_layers, batch_first=True,
                          bidirectional=bidirectional, device=self.device) #lstm
        self.avgPool = (nn.AvgPool2d(kernel_size=(3, 3), stride=1, padding=(1,1)))
        self.maxPool = (nn.MaxPool2d(kernel_size=(3, 3), stride=1, padding=(1,1)))
        self.conv3d = nn.Conv3d(in_channels=2, out_channels=1, kernel_size=(1, 2, 2), stride=1, padding='same')
        
        if bidirectional:
            self.tdfc = nn.Linear(2*hidden_size, 20, device=self.device) #fully connected last layer
            self.fc = nn.Linear(20, nClasses, device=self.device) #fully connected last layer
        else:
            self.tdfc = nn.Linear(hidden_size, 20, device=self.device) #fully connected last layer
            self.fc = nn.Linear(20, nClasses, device=self.device) #fully connected last layer
        self.relu = nn.ReLU(inplace=True)
        self.bn1 = nn.BatchNorm2d(32)
        
        self.softmax = nn.Softmax()
        self.softmax_last = nn.Softmax(dim=1)
    
    def forward(self,x):
        # print(x.shape, end=' ')
        x = x.unsqueeze(1)
        x = self.relu(self.bn1(self.conv2d_1(x)))
        x = self.DSConv_1(x)

        x_FAM = self.softmax(torch.squeeze(self.conv3d(torch.cat((\
            torch.unsqueeze(self.avgPool(x), 1), torch.unsqueeze(self.maxPool(x), 1)), 1))))
        x = torch.mul(x, x_FAM)
        x = self.DSConv_2(x)

        x_FAM = self.softmax(torch.squeeze(self.conv3d(torch.cat((\
            torch.unsqueeze(self.avgPool(x), 1), torch.unsqueeze(self.maxPool(x), 1)), 1))))
        x = torch.mul(x, x_FAM)
        x = self.DSConv_3(x)

        GAP_1 = nn.AvgPool2d(x.shape[2:])
        x = torch.unsqueeze(torch.squeeze(GAP_1(x)), -1)
        
        if self.bidirectional:
            h_0 = torch.zeros(2*self.num_layers, x.size(0), self.hidden_size).to(self.device) #hidden state
            c_0 = torch.zeros(2*self.num_layers, x.size(0), self.hidden_size).to(self.device) #internal state
        else:
            h_0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(self.device)
            c_0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(self.device)
        hi, (hn, _) = self.lstm(x, (h_0, c_0)) #lstm with input, hidden, and internal state

        out = self.tdfc(hi) #Final Output
        # print(out.shape)
        GAP_2 = nn.AvgPool1d(out.shape[1])
        out = torch.squeeze(GAP_2(torch.permute(out, (0, 2, 1))))
        out = self.fc(out)
        out = self.softmax_last(out)

        return out
    


class LSTMNet_STCnew(nn.Module):
    def __init__(self, nClasses, input_size, bidirectional, hidden_size, num_layers, seq_length, device):
        super(LSTMNet_STCnew, self).__init__()
        self.nClasses = nClasses #number of classes
        self.num_layers = num_layers #number of layers
        self.input_size = input_size #input size
        self.bidirectional = bidirectional #flag indicating whether LSTM is bidirectional
        self.hidden_size = hidden_size #hidden state
        self.seq_length = seq_length #sequence length
        self.device = device

        self.conv2d_1 = nn.Sequential(
            nn.Conv2d(in_channels=1, out_channels=32, kernel_size=(2, 2), stride=2, padding=(0,0)),
            nn.BatchNorm2d(32),
            nn.LeakyReLU(negative_slope=0.01, inplace=True)
        )
        self.DSConv_1 = nn.Sequential(
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=(2, 2), stride=1, padding='same'),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(negative_slope=0.01, inplace=True),
            nn.Conv2d(in_channels=64, out_channels=64, kernel_size=(2, 2), stride=2, padding=(0,1)),
            nn.BatchNorm2d(64),
            nn.LeakyReLU(negative_slope=0.01, inplace=True)
        )
        self.DSConv_2 = nn.Sequential(
            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=(2, 2), stride=1, padding='same'),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(negative_slope=0.01, inplace=True),
            nn.Conv2d(in_channels=128, out_channels=128, kernel_size=(2, 2), stride=2, padding=(0,1)),
            nn.BatchNorm2d(128),
            nn.LeakyReLU(negative_slope=0.01, inplace=True)
        )
        self.DSConv_3 = nn.Sequential(
            nn.Conv2d(in_channels=128, out_channels=512, kernel_size=(2, 2), stride=1, padding='same'),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(negative_slope=0.01, inplace=True),
            nn.Conv2d(in_channels=512, out_channels=512, kernel_size=(2, 2), stride=2, padding=(0,0)),
            nn.BatchNorm2d(512),
            nn.LeakyReLU(negative_slope=0.01, inplace=True)
        )

        self.lstm = nn.LSTM(input_size=input_size, 
                            hidden_size=hidden_size,
                            num_layers=num_layers, 
                            batch_first=True,
                            bidirectional=bidirectional, 
                            dropout=0.2,  # Add dropout between LSTM layers
                            device=self.device)

        self.avgPool = (nn.AvgPool2d(kernel_size=(3, 3), stride=1, padding=(1,1)))
        self.maxPool = (nn.MaxPool2d(kernel_size=(3, 3), stride=1, padding=(1,1)))
        self.conv3d = nn.Conv3d(in_channels=2, out_channels=1, kernel_size=(1, 2, 2), stride=1, padding='same')
        
        if bidirectional:
            self.tdfc = nn.Linear(2*hidden_size, 20, device=self.device) #fully connected last layer
            self.fc = nn.Linear(20, nClasses, device=self.device) #fully connected last layer
        else:
            self.tdfc = nn.Linear(hidden_size, 20, device=self.device) #fully connected last layer
            self.fc = nn.Linear(20, nClasses, device=self.device) #fully connected last layer
        self.relu = nn.LeakyReLU(negative_slope=0.01, inplace=True)
        self.bn1 = nn.BatchNorm2d(32)

        self.dropout = nn.Dropout(p=0.3)
        self.softmax = nn.Softmax()
        self.softmax_last = nn.LogSoftmax(dim=1)
    
    def forward(self,x):
        # print(x.shape, end=' ')
        x = x.unsqueeze(1)
        x = self.relu(self.bn1(self.conv2d_1(x)))
        x = self.DSConv_1(x)

        x_FAM = self.softmax(torch.squeeze(self.conv3d(torch.cat((\
            torch.unsqueeze(self.avgPool(x), 1), torch.unsqueeze(self.maxPool(x), 1)), 1))))
        x = torch.mul(x, x_FAM)
        x = self.DSConv_2(x)

        x_FAM = self.softmax(torch.squeeze(self.conv3d(torch.cat((\
            torch.unsqueeze(self.avgPool(x), 1), torch.unsqueeze(self.maxPool(x), 1)), 1))))
        x = torch.mul(x, x_FAM)
        x = self.DSConv_3(x)

        GAP_1 = nn.AvgPool2d(x.shape[2:])
        x = torch.unsqueeze(torch.squeeze(GAP_1(x)), -1)
        
        if self.bidirectional:
            h_0 = torch.zeros(2*self.num_layers, x.size(0), self.hidden_size).to(self.device) #hidden state
            c_0 = torch.zeros(2*self.num_layers, x.size(0), self.hidden_size).to(self.device) #internal state
        else:
            h_0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(self.device)
            c_0 = torch.zeros(self.num_layers, x.size(0), self.hidden_size).to(self.device)
        hi, (hn, _) = self.lstm(x, (h_0, c_0)) #lstm with input, hidden, and internal state

        out = self.tdfc(hi) #Final Output
        # print(out.shape)
        GAP_2 = nn.AvgPool1d(out.shape[1])
        out = torch.squeeze(GAP_2(torch.permute(out, (0, 2, 1))))
        out = self.dropout(out)
        out = self.fc(out)
        # out = self.softmax_last(out)

        return out



class ImgFiCNN(nn.Module):
    """
    Input:  (B, 4, 6, 49, 26)  -> reshaped to (B, 104, 6, 49)
    Output: logits (B, num_classes)
    """
    def __init__(self, num_classes: int, device, in_pairs: int = 4, n_subc: int = 26,
                 use_groupnorm: bool = True, dropout_p: float = 0.6):
        super().__init__()
        in_ch = in_pairs * n_subc  # 4*26 = 104

        self.stem = nn.Sequential(
            nn.Conv2d(in_ch, 32, kernel_size=1, bias=False),
            (nn.GroupNorm(8, 32) if use_groupnorm else nn.BatchNorm2d(32)),
            nn.ReLU(inplace=True)
        )

        self.block1 = nn.Sequential(
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            (nn.GroupNorm(8, 64) if use_groupnorm else nn.BatchNorm2d(64)),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(2, 2), stride=(2, 2))
        )

        self.block2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1, bias=False),
            (nn.GroupNorm(8, 128) if use_groupnorm else nn.BatchNorm2d(128)),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(1, 2), stride=(1, 2))
        )

        self.block3 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1, bias=False),
            (nn.GroupNorm(8, 256) if use_groupnorm else nn.BatchNorm2d(256)),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=(1, 2), stride=(1, 2))
        )

        # ---- Head
        self.gap = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(p=dropout_p)
        self.fc = nn.Linear(256, num_classes)
        self.device = device

    def forward(self, x):
        # x: (B, 4, 6, 49, 26) -> (B, 104, 6, 49)
        B, nPairs, nFreq, nFrames, nSC = x.shape
        x = x.view(x.shape[0], nPairs * nSC, nFreq, nFrames)

        x = self.stem(x)     # (B, 32, 6, 49)
        x = self.block1(x)   # (B, 64, 3, 24)
        x = self.block2(x)   # (B, 128, 3, 12)
        x = self.block3(x)   # (B, 256, 3, 6)

        x = self.gap(x)      # (B, 256, 1, 1)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        return self.fc(x)
    


import torch
import torch.nn as nn


class ViTNet_CSI(nn.Module):
    """
    CSI Vision Transformer.

    Two input modes, matching the two pipelines evaluated in Luo et al.,
    "Vision Transformers for HAR Using WiFi CSI", IEEE IoT-J 11(17), 2024:

    input_mode='stft' (default; the paper's UT-HAR pipeline, Fig. 1)
        Consumes the STFT feature produced by compute_stft_feature():
            x: [batch, nLinks, nFreq, nFrames, nSubC]  e.g. [B, 4, 6, 49, 26]
        Internal time-frequency image (links as channels):
            [batch, 4, nFreq*nSubC, nFrames]           e.g. [B, 4, 156, 49]
        The paper reports that ViTs perform markedly better on spectrogram
        input than on raw CSI (Sec. IV-D), so this is the default.

    input_mode='csi' (the paper's NTU-Fi pipeline)
        Consumes raw flattened CSI:
            x: [batch, seq_length, nRX*nTX*nSubC]      e.g. [B, 250, 104]
        Feature ordering assumption (RX-major):
            RX0-TX0: 26 subcarriers
            RX0-TX1: 26 subcarriers
            RX1-TX0: 26 subcarriers
            RX1-TX1: 26 subcarriers
        Internal CSI image:
            [batch, 4, 26, 250]

    Note: the paper flattens antenna x subcarrier into a single-channel 2-D
    image, whereas this implementation keeps the nLinks MIMO streams as conv
    input channels. That preserves the parallel-measurement structure of the
    2x2 RUAR array and keeps the token count tractable.
    """

    def __init__(
        self,
        nClasses,
        device="cpu",
        input_mode="stft",
        seq_length=250,
        num_rx=2,
        num_tx=2,
        num_subcarriers=26,
        num_freq=6,
        num_frames=49,
        patch_size=None,
        embed_dim=128,
        num_heads=4,
        num_layers=4,
        mlp_dim=512,
        dropout=0.1,
    ):
        super().__init__()

        if input_mode not in ("stft", "csi"):
            raise ValueError(
                f"input_mode must be 'stft' or 'csi', got {input_mode!r}."
            )

        self.nClasses = nClasses
        # getPreds_CNN()/getPreds() read model.device, so keep the same
        # convention as VarLSTMNet/ImgFiCNN.
        self.device = device
        self.input_mode = input_mode
        self.seq_length = seq_length
        self.num_rx = num_rx
        self.num_tx = num_tx
        self.num_subcarriers = num_subcarriers
        self.num_freq = num_freq
        self.num_frames = num_frames
        self.num_links = num_rx * num_tx
        self.input_size = (
            num_rx * num_tx * num_subcarriers
        )

        # Geometry of the 2-D image handed to the patch embedding.
        if input_mode == "stft":
            # [B, nLinks, nFreq*nSubC, nFrames]
            image_height = num_freq * num_subcarriers
            image_width = num_frames
            if patch_size is None:
                patch_size = (num_freq, 7)
            height_name, width_name = "num_freq*num_subcarriers", "num_frames"
        else:
            # [B, nLinks, nSubC, seq_length]
            image_height = num_subcarriers
            image_width = seq_length
            if patch_size is None:
                patch_size = (2, 25)
            height_name, width_name = "num_subcarriers", "seq_length"

        height_patch, width_patch = patch_size

        if image_height % height_patch != 0:
            raise ValueError(
                f"{height_name}={image_height} must be "
                f"divisible by patch_size[0]={height_patch}."
            )

        if image_width % width_patch != 0:
            raise ValueError(
                f"{width_name}={image_width} must be "
                f"divisible by patch_size[1]={width_patch}."
            )

        if embed_dim % num_heads != 0:
            raise ValueError(
                f"embed_dim={embed_dim} must be "
                f"divisible by num_heads={num_heads}."
            )

        self.image_height = image_height
        self.image_width = image_width
        self.patch_size = (height_patch, width_patch)

        self.num_height_patches = image_height // height_patch
        self.num_width_patches = image_width // width_patch
        self.num_patches = (
            self.num_height_patches
            * self.num_width_patches
        )

        # stft: [B, 4, 156, 49] -> [B, embed_dim, 26, 7]
        # csi:  [B, 4,  26, 250] -> [B, embed_dim, 13, 10]
        self.patch_embedding = nn.Conv2d(
            in_channels=self.num_links,
            out_channels=embed_dim,
            kernel_size=(
                height_patch,
                width_patch,
            ),
            stride=(
                height_patch,
                width_patch,
            ),
        )

        self.cls_token = nn.Parameter(
            torch.zeros(1, 1, embed_dim)
        )

        self.position_embedding = nn.Parameter(
            torch.zeros(
                1,
                self.num_patches + 1,
                embed_dim,
            )
        )

        self.embedding_dropout = nn.Dropout(dropout)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=mlp_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )

        self.transformer = nn.TransformerEncoder(
            encoder_layer=encoder_layer,
            num_layers=num_layers,
            norm=nn.LayerNorm(embed_dim),
        )

        self.classifier = nn.Sequential(
            nn.LayerNorm(embed_dim),
            nn.Dropout(dropout),
            nn.Linear(embed_dim, nClasses),
        )

        self._initialize_weights()

    def _initialize_weights(self):
        nn.init.trunc_normal_(
            self.cls_token,
            std=0.02,
        )

        nn.init.trunc_normal_(
            self.position_embedding,
            std=0.02,
        )

        nn.init.trunc_normal_(
            self.patch_embedding.weight,
            std=0.02,
        )

        if self.patch_embedding.bias is not None:
            nn.init.zeros_(self.patch_embedding.bias)

        for module in self.classifier.modules():
            if isinstance(module, nn.Linear):
                nn.init.trunc_normal_(
                    module.weight,
                    std=0.02,
                )

                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def reshape_stft(self, x):
        """
        [B, L, F, T, SC]      (compute_stft_feature output)
        -> [B, L, F, SC, T]
        -> [B, L, F*SC, T]
        """
        if x.ndim != 5:
            raise ValueError(
                "input_mode='stft' expects shape "
                "[batch, links, freq, frames, subcarriers], "
                f"but received {tuple(x.shape)}."
            )

        batch_size, num_links, num_freq, num_frames, num_subcarriers = x.shape

        if num_links != self.num_links:
            raise ValueError(
                f"Expected {self.num_links} MIMO links, "
                f"but received {num_links}."
            )

        if num_freq != self.num_freq:
            raise ValueError(
                f"Expected {self.num_freq} STFT frequency bins, "
                f"but received {num_freq}."
            )

        if num_frames != self.num_frames:
            raise ValueError(
                f"Expected {self.num_frames} STFT frames, "
                f"but received {num_frames}."
            )

        if num_subcarriers != self.num_subcarriers:
            raise ValueError(
                f"Expected {self.num_subcarriers} subcarriers, "
                f"but received {num_subcarriers}."
            )

        # [B, L, F, SC, T]
        x = x.permute(0, 1, 2, 4, 3)

        # [B, L, F*SC, T]
        x = x.reshape(
            batch_size,
            self.num_links,
            num_freq * num_subcarriers,
            num_frames,
        )

        return x.contiguous()

    def reshape_csi(self, x):
        """
        [B, T, 104]
        -> [B, T, RX, TX, SC]
        -> [B, RX, TX, SC, T]
        -> [B, 4, SC, T]
        """
        if x.ndim != 3:
            raise ValueError(
                "Expected input shape [batch, time, features], "
                f"but received {tuple(x.shape)}."
            )

        batch_size, time_length, feature_size = x.shape

        if time_length != self.seq_length:
            raise ValueError(
                f"Expected {self.seq_length} time samples, "
                f"but received {time_length}."
            )

        if feature_size != self.input_size:
            raise ValueError(
                f"Expected {self.input_size} CSI features, "
                f"but received {feature_size}."
            )

        # RX-major:
        # [B, T, RX, TX, SC]
        x = x.reshape(
            batch_size,
            self.seq_length,
            self.num_rx,
            self.num_tx,
            self.num_subcarriers,
        )

        # [B, RX, TX, SC, T]
        x = x.permute(0, 2, 3, 4, 1)

        # [B, RX*TX, SC, T]
        x = x.reshape(
            batch_size,
            self.num_links,
            self.num_subcarriers,
            self.seq_length,
        )

        return x.contiguous()

    def forward_features(self, x):
        batch_size = x.size(0)

        # stft: [B, 4, 6, 49, 26] -> [B, 4, 156, 49]
        # csi:  [B, 250, 104]     -> [B, 4,  26, 250]
        if self.input_mode == "stft":
            x = self.reshape_stft(x)
        else:
            x = self.reshape_csi(x)

        # -> [B, embed_dim, H/pH, W/pW]
        x = self.patch_embedding(x)

        # -> [B, embed_dim, 130]
        # -> [B, 130, embed_dim]
        x = x.flatten(start_dim=2).transpose(1, 2)

        cls_token = self.cls_token.expand(
            batch_size,
            -1,
            -1,
        )

        # [B, 131, embed_dim]
        x = torch.cat((cls_token, x), dim=1)
        x = x + self.position_embedding
        x = self.embedding_dropout(x)

        x = self.transformer(x)

        return x[:, 0]

    def forward(self, x):
        features = self.forward_features(x)

        # Return logits for CrossEntropyLoss.
        return self.classifier(features)    