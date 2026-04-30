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

        # att = torch.squeeze(torch.tanh(torch.tensordot(hi, self.attWeight, dims=1) + self.attBias))
        # if hi.shape[0] == 1:
        #     att = torch.unsqueeze(att, 0)
        # att = self.softmax(att)
        # hi = torch.mul(hi, torch.unsqueeze(att, 2))

        # hi = hi.reshape(hi.shape[0], -1) #reshaping the data for Dense layer next
        # out = self.relu(hi)
        # out = self.fc(out) #Final Output
        # out = self.softmax(out)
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