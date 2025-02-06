import time
import torch

from scipy import signal
from scipy.stats import kurtosis
from scipy.stats import skew

import numpy as np

from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence
import torch.nn as nn
from torch import linalg as LA
from torch.cuda import FloatTensor


def collate_fn(batch):
    inputs = []
    labels = []
    for i in range(len(batch)):
        inputs.append(batch[i]['input'])
        labels.append(batch[i]['label'])

    inputs_padded = pad_sequence([torch.tensor(seq) for seq in inputs],\
                                batch_first=True,\
                                padding_value=0)
    labels = torch.tensor(labels)

    return inputs_padded, labels


def init_weights(m):
    if isinstance(m, nn.Linear):
        torch.nn.init.xavier_uniform_(m.weight)
        m.bias.data.fill_(0.1)

class FGMDataset(Dataset):
    def __init__(self, dataDict, device, normalize=True, nSubC=30, nRX=3, padLen=0, attAmpRatio=0.0):
        self.device = device
        self.obs = dataDict['obs'] # using IQ sample value
        self.FGM = dataDict['FGM']
        self.labels = dataDict['label'].long()
        self.normalize = normalize
        self.nSubC = nSubC
        self.nRX = nRX
        self.attAmpRatio = attAmpRatio

    def __len__(self):
        return len(self.obs)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()

        obs = self.obs[idx]
        FGM = self.FGM[idx]
        # obs = self.obs[idx].clone().detach().requires_grad_(True)
        # FGM = self.FGM[idx].clone().detach().requires_grad_(True)
        # torch.tensor(self.obs[idx], device=self.device)
        if self.normalize:
            obs = obs.to(self.device) * torch.numel(obs) /\
                (LA.norm(obs).to(self.device) * self.nSubC * self.nRX)
            FGM = FGM.to(self.device) * torch.numel(FGM) /\
                (LA.norm(FGM).to(self.device) * self.nSubC * self.nRX) * self.attAmpRatio
        label = self.labels[idx].clone().detach()
        
        return {'obs': obs, 'label': label, 'FGM': FGM}

class CSIDataset(Dataset):
    def __init__(self,\
                dataDict,\
                device,\
                normalize=False,\
                nSubC=1,\
                nRX=1,\
                padLen=0):
        self.features = dataDict['input'] # using IQ sample value
        self.labels = dataDict['label']
        self.device = device
        self.normalize = normalize
        self.nSubC = nSubC
        self.nRX = nRX
        self.padLen = padLen

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()
            
        data = torch.tensor(self.features[idx], device=self.device).float()
        # data = torch.tensor(self.features[idx], device=self.device)
        data = data[self.padLen:, :]
        if self.normalize:
            data = data * torch.numel(data) /\
                (LA.norm(data) * self.nSubC * self.nRX)
        # print(LA.norm(data))

        label = torch.tensor(self.labels[idx], device=self.device).long()
        # print('getitem', data.shape)
        return {'input': data, 'label': label}


def getAdvMIMO(batchInput, attSig, device):
    nRX = 3
    nSubC = 30

    batchInputNRX = torch.Tensor().to(device)
    attSigNRX = torch.Tensor().to(device)
    # print(batchInput.shape, attSigNRX.shape)
    for iRX in range(nRX):
        batchInputRX = torch.unsqueeze(batchInput[:, :, (iRX*nSubC):((iRX+1)*nSubC)], 3)
        attSigRX = torch.unsqueeze(attSig[:, :, (iRX*nSubC):((iRX+1)*nSubC)], 3)

        attSigNRX = torch.cat((attSigNRX, attSigRX), 3)
        batchInputNRX = torch.cat((batchInputNRX, batchInputRX), 3)
    
    attSigCoeffMIMO = torch.div(torch.mul(batchInputNRX, attSigNRX).sum(dim=3),\
                               (torch.square(batchInputNRX).sum(dim=3)+1e-9))
    for iRX in range(nRX):
        attSig[:, :, (iRX*nSubC):((iRX+1)*nSubC)] = attSigCoeffMIMO

    return attSig


def getAcc(loader,\
        modelTarget,\
        modelSurro,\
        dSampTarget,\
        dSampSurro,\
        remoteAtt=True,\
        varLen=True,\
        dataWin=False,\
        attAmpRatio=0.0,\
        attType='random',\
        seqLen=1000,\
        trLoader=None):
    
    # get accuracy from predictions
    pred_l,label_l = getPreds(loader,\
                            modelTarget,\
                            modelSurro,\
                            dSampTarget,\
                            dSampSurro,\
                            remoteAtt=remoteAtt,\
                            varLen=varLen,\
                            dataWin=dataWin,\
                            attAmpRatio=attAmpRatio,\
                            attType=attType,\
                            seqLen=seqLen,\
                            trLoader=trLoader)

    correct = 0.
    for pred, label in zip(pred_l,label_l):
        # print(pred_l, label_l)
        correct += (pred==label)

    return correct/len(pred_l)


def getPreds(loader,\
            modelTarget,\
            modelSurro,\
            dSampTarget,\
            dSampSurro,\
            remoteAtt=True,\
            varLen=True,\
            dataWin=False,\
            attAmpRatio=1e-6,\
            attType='random',\
            slideLen=200,\
            seqLen=1000,\
            trLoader=None,\
            inputLenTime=5):
    
    # get predictions from network
    # dSampRatio = int(dSampSurro/dSampTarget)
    device = modelTarget.device
    modelTarget.eval()
    pred_l  = []
    label_l = []

    if attType == 'whiteFGM':
        modelTarget.train()
    elif attType == 'blackFGM' or attType == 'univFGM':
        modelSurro.train()

    if attType == 'univFGM':        
        labelList = list()
        lenList = list()
        for batch in trLoader:
            batchInput, batchLabel = batch
            for input, label in zip(batchInput, batchLabel):
                labelList.append(label.item())
                lenList.append(input.size(0))
        
        classList = set(labelList)
        longestLenList = list()
        avgAttSigList = list()
        for classElem in classList:
            longestLenList.append(max([lenList[i] for i in range(len(lenList)) if labelList[i] == classElem]))
            avgAttSigList.append(torch.zeros(1, longestLenList[-1], batchInput.shape[-1], device=device))
        
        for batch in trLoader:
            batchInput, batchLabel = batch
            batchLabel = batchLabel.to(device)

            batchInput.requires_grad = True
            loss = nn.CrossEntropyLoss()
            modelSurro.zero_grad()
            loss = loss(modelSurro(batchInput), batchLabel)
            loss.backward()
            attSigBatch = batchInput.grad.data

            for attSig, label in zip(attSigBatch, batchLabel):
                attSigResam = torch.from_numpy(signal.resample_poly(attSig.cpu(),\
                                                longestLenList[label.item()],\
                                                attSig.size(0),\
                                                axis=0)).to(device)
                attSigNorm = torch.div(attSigResam.view(1, -1),\
                                                LA.norm(attSigResam.view(1, -1), dim=1).unsqueeze(1))\
                                                .view(longestLenList[label.item()], -1)
                avgAttSigList[label.item()] += attSigNorm

    tsLoader = loader
    for batch in tsLoader:
        batchInput, batchLabel = batch
        batchLabel = batchLabel.to(device)
        # if dSampRatio != 1:
        #     batchInput = torch.from_numpy(signal.resample_poly(batchInput.cpu(), 1, dSampRatio, axis=1)).to(device)
        
        if attType == 'random':
            attSig = torch.randn(batchInput.shape, device=device)

        elif attType == 'whiteFGM' or attType == 'blackFGM':
            batchInput.requires_grad = True
            loss = nn.CrossEntropyLoss()
            if attType == 'whiteFGM':
                modelTarget.zero_grad()
                loss = loss(modelTarget(batchInput), batchLabel)
            elif attType == 'blackFGM':
                modelSurro.zero_grad()
                loss = loss(modelSurro(batchInput), batchLabel)
            
            loss.backward()
            attSig = batchInput.grad.data
        
        elif attType == 'univFGM':
            attSig = torch.from_numpy(\
                signal.resample_poly(\
                avgAttSigList[batchLabel.item()].cpu(),\
                batchInput.size(1),\
                longestLenList[batchLabel.item()],\
                axis=1)).to(device)
            # print(attSig.shape, batchInput.shape)
            # should be checked if it can handle batchSize > 1
            
        if remoteAtt:
            attSig = getAdvMIMO(batchInput, attSig, device)
            LTF = torch.ones(batchInput.shape, device=device)
            attSigNorm = attAmpRatio * torch.mean(torch.abs(LTF.view(batchInput.shape[0], -1)), dim=1) *\
                torch.div(attSig, torch.mean(torch.abs(attSig.view(batchInput.shape[0], -1)), dim=1).unsqueeze(1))
            batchInput = torch.mul(batchInput, (LTF+attSigNorm))

        else:
            attSig = attSig.view(batchInput.shape[0], -1)
            # attSigAmp = LA.norm(inputFlatten, dim=1) * attAmpRatio
            inputFlatten = batchInput.view(batchInput.shape[0], -1)
            inputAttSigFlatten = inputFlatten +\
                torch.mul(torch.div(attSig, LA.norm(attSig, dim=1).unsqueeze(1)),\
                (LA.norm(inputFlatten, dim=1) * attAmpRatio).unsqueeze(1))
            batchInput = inputAttSigFlatten.view(batchInput.shape)
            # print(LA.norm(inputAttSigFlatten), LA.norm(inputFlatten, dim=1) * attAmpRatio)
        batchTargetLabel = batchLabel
        
        outputs = modelTarget(batchInput)
        pred_l.extend(outputs.detach().max(dim=1).indices.cpu().tolist())
        label_l.extend(batchTargetLabel.cpu().tolist())
            
    return pred_l, label_l



def getPredsGAIL(obs, noises, labels, model, attAmpRatio=0.0, padLen=0):
    # get predictions from network
    device = model.device
    model.eval()
    pred_l   = []
    label_l = [] 
    
    # start = time.time()
    for ob, noise, label in zip(obs, noises, labels):
        # print("ob", ob.shape, "noise", noise.shape)
        obWoPad = ob[padLen:, :]
        # print('obWoPad:', obWoPad.shape, 'noise:', noise.shape, attAmpRatio)
        obFlatten = torch.flatten(obWoPad)
        noiseAmp = LA.norm(obFlatten) * attAmpRatio
        noiseFlatten = torch.flatten(noise)
        noiseNormalized = torch.mul(torch.div(noiseFlatten,\
                LA.norm(noiseFlatten)), noiseAmp)
        noise = noiseNormalized.view(obWoPad.shape)

        obWNoise = obWoPad + noise
        obWNoise = obWoPad.to(device) + noise.to(device)
        # print(obWoPad.shape, noise.shape, LA.norm(obWoPad).item(), LA.norm(noiseFlatten).item())
        outputs = model(obWNoise.unsqueeze(0))

        pred_l.extend(outputs.detach().max(dim=1).indices.cpu().tolist())
        label_l.append(label.cpu())
        
    return pred_l, label_l


def getFeatAAE(dataCSI, nFeat=40):
    nRX = 3
    nSubC = 30
    winSize = 3
    dataCSI = torch.Tensor.numpy(dataCSI)
    dataCSIAmp_meanSC = np.empty((0, dataCSI.shape[0]))
    # print(dataCSI.shape, end=' ')
    # print(dataCSI)
    for iRX in range(nRX):
        dataCSIAmp_meanSC = np.append(dataCSIAmp_meanSC, np.expand_dims(np.mean(np.abs(dataCSI[:, iRX*nSubC:(iRX+1)*nSubC]), axis=1), 0), 0)
    # print(dataCSIAmp_meanSC.shape, end=' ')
    dataCSIAmp_zeroMean = dataCSIAmp_meanSC - np.expand_dims(np.mean(dataCSIAmp_meanSC, axis=1), 1)
    # print(dataCSIAmp_zeroMean.shape)

    dataCSIAmpMat = np.empty((nRX, 0, dataCSI.shape[0]-2))
    for winIdx in range(winSize):
        dataCSIAmpMat = np.append(dataCSIAmpMat, np.expand_dims(dataCSIAmp_zeroMean[:, winIdx:winIdx+dataCSI.shape[0]-2], 1), axis=1)
    dataCSI_stdevSeq = np.mean(np.square(dataCSIAmpMat), axis=1)
    iRX_elim = np.argmin(np.max(dataCSI_stdevSeq, axis=1) - np.min(dataCSI_stdevSeq, axis=1))
    iRX_elim_idx = np.arange(iRX_elim*nSubC, (iRX_elim+1)*nSubC)

    dataCSI_elimAnt = np.delete(dataCSI, iRX_elim_idx, axis=1)
    dataCSI_elimAnt_amp = np.zeros((dataCSI_elimAnt.shape[0], 2))
    dataCSI_elimAnt_angle = np.zeros((dataCSI_elimAnt.shape[0], 2))

    dataCSI_elimAnt_amp[:, 0] = np.mean(np.abs(dataCSI_elimAnt[:, :nSubC]), axis=1)
    dataCSI_elimAnt_amp[:, 1] = np.mean(np.abs(dataCSI_elimAnt[:, nSubC:]), axis=1)
    
    dataCSI_elimAnt_angle[:, 0] = np.mean(np.angle(dataCSI_elimAnt[:, :nSubC]), axis=1)
    dataCSI_elimAnt_angle[:, 1] = np.mean(np.angle(dataCSI_elimAnt[:, nSubC:]), axis=1)
    # dataCSI_elimAnt_angle = np.mean(np.angle(dataCSI_elimAnt), axis=1)

    # print(dataCSI_elimAnt_amp.shape, dataCSI_elimAnt_angle.shape)

    datasetFeat = np.empty((0, nFeat))
    dataFeat = np.empty((nFeat))

    # print(dataCSI_elimAnt_amp.shape, end=' ')
    # print(np.mean(dataCSI_elimAnt_amp, axis=0).shape, dataFeat[0:2].shape)
    if nFeat == 14:
        dataFeat[0:2] = np.std(dataCSI_elimAnt_amp, axis=0)
        dataFeat[2:4] = np.var(dataCSI_elimAnt_amp, axis=0)
        dataFeat[4:6] = kurtosis(dataCSI_elimAnt_amp, axis=0)
        dataFeat[6:8] = skew(dataCSI_elimAnt_amp, axis=0)
        dataFeat[8] = np.mean(dataCSI_elimAnt_amp[:, 0], axis=0) / np.std(dataCSI_elimAnt_amp[:, 0], axis=0)
        dataFeat[9] = np.mean(np.abs(dataCSI_elimAnt_amp[:, 0] - np.mean(dataCSI_elimAnt_amp[:, 0], axis=0)), axis=0)
        dataFeat[10] = np.mean(dataCSI_elimAnt_angle[:, 1], axis=0)
        dataFeat[11] = np.var(dataCSI_elimAnt_angle[:, 0], axis=0)
        dataFeat[12] = skew(dataCSI_elimAnt_angle[:, 0], axis=0)
        dataFeat[13] = np.mean(np.square(dataCSI_elimAnt_angle[:, 1]), axis=0)
    elif nFeat == 40:
        dataFeat[0:2] = np.mean(dataCSI_elimAnt_amp, axis=0)
        dataFeat[2:4] = np.std(dataCSI_elimAnt_amp, axis=0)
        dataFeat[4:6] = np.var(dataCSI_elimAnt_amp, axis=0)
        dataFeat[6:8] = np.max(dataCSI_elimAnt_amp, axis=0)
        dataFeat[8:10] = np.min(dataCSI_elimAnt_amp, axis=0)
        dataFeat[10:12] = kurtosis(dataCSI_elimAnt_amp, axis=0)
        dataFeat[12:14] = skew(dataCSI_elimAnt_amp, axis=0)
        dataFeat[14:16] = dataFeat[0:2] / (dataFeat[2:4] + 1e-7)
        dataFeat[16:18] = np.mean(np.square(dataCSI_elimAnt_amp), axis=0)
        dataFeat[18:20] = np.mean(np.abs(dataCSI_elimAnt_amp - np.mean(dataCSI_elimAnt_amp, axis=0)), axis=0)

        dataFeat[20:22] = np.mean(dataCSI_elimAnt_angle, axis=0)
        dataFeat[22:24] = np.std(dataCSI_elimAnt_angle, axis=0)
        dataFeat[24:26] = np.var(dataCSI_elimAnt_angle, axis=0)
        dataFeat[26:28] = np.max(dataCSI_elimAnt_angle, axis=0)
        dataFeat[28:30] = np.min(dataCSI_elimAnt_angle, axis=0)
        dataFeat[30:32] = kurtosis(dataCSI_elimAnt_angle, axis=0)
        dataFeat[32:34] = skew(dataCSI_elimAnt_angle, axis=0)
        dataFeat[34:36] = dataFeat[20:22] / (dataFeat[22:24] + 1e-7)
        dataFeat[36:38] = np.mean(np.square(dataCSI_elimAnt_angle), axis=0)
        dataFeat[38:40] = np.mean(np.abs(dataCSI_elimAnt_angle - np.mean(dataCSI_elimAnt_angle, axis=0)), axis=0)

    return dataFeat