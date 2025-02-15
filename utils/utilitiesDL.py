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