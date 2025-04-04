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
    
    inputs_padded = pad_sequence([seq.clone().detach() for seq in inputs],\
                                batch_first=True,\
                                padding_value=0)
    labels = torch.tensor(labels)
    
    if 'FGM' in batch[i].keys():
        FGMs = []
        for i in range(len(batch)):
            FGMs.append(batch[i]['FGM'])
        FGMs = pad_sequence([seq.clone().detach() for seq in FGMs],\
                            batch_first=True,\
                            padding_value=0)

        return inputs_padded, labels, FGMs
    else:
        return inputs_padded, labels

def init_weights(m):
    if isinstance(m, nn.Linear):
        torch.nn.init.xavier_uniform_(m.weight)
        m.bias.data.fill_(0.1)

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
        if 'FGM' in dataDict.keys():
            self.FGM = dataDict['FGM']
        else:
            self.FGM = None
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
        label = self.labels[idx].clone().detach().long()
        # label = torch.tensor(self.labels[idx], device=self.device).long()

        data = data[self.padLen:, :]
        if self.normalize:
            data = data * torch.numel(data) /\
                (LA.norm(data) * self.nSubC * self.nRX)

        if self.FGM is None:
            return {'input': data, 'label': label}
        else:
            FGM = torch.tensor(self.FGM[idx], device=self.device).float()
            # if self.normalize:
            #     FGM = FGM * torch.numel(FGM) /\
            #         (LA.norm(FGM) * self.nSubC * self.nRX)
            return {'input': data, 'label': label, 'FGM': FGM}
        # print(LA.norm(data))

def getFGM(batchInput, batchLabel, model):
    loss = nn.CrossEntropyLoss()
    batchInput.requires_grad = True
    model.zero_grad()
    loss = loss(model(batchInput), batchLabel)
    loss.backward()
    attSig = batchInput.grad.data

    return attSig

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

def getRealAdv(advSig, attAmpRatio, device):
    advSig = advSig[0].to(device)
    LTF = torch.ones((advSig.shape[1]), device=device)
    realAdvSig = torch.empty((advSig.shape), device=device)

    for i, advSigElem in enumerate(advSig):
        if i == 0:
            realAdvSig[i] = advSigElem *\
                attAmpRatio / LA.norm(advSigElem).item() * LA.norm(LTF).item()
        else:
            realAdvSig[i] = advSigElem / LA.norm(advSig[:i+1, :]) * (i**0.5) *\
                attAmpRatio / (LA.norm(LTF).item() / torch.numel(LTF))
    return realAdvSig

def getAcc(loader,\
        modelTarget,\
        modelSurro,\
        dSampTarget,\
        dSampSurro,\
        remoteAtt=True,\
        modelWin=False,\
        dataWin=False,\
        attAmpRatio=1e-7,\
        attType='random',\
        seqLen=500,\
        inputLen=0,\
        slideLen=100,\
        surroLoader=None):
    
    # get accuracy from predictions
    pred_l,label_l = getPreds(loader,\
                            modelTarget,\
                            modelSurro,\
                            dSampTarget,\
                            dSampSurro,\
                            remoteAtt=remoteAtt,\
                            modelWin=modelWin,\
                            dataWin=dataWin,\
                            attAmpRatio=attAmpRatio,\
                            attType=attType,\
                            seqLen=seqLen,\
                            inputLen=inputLen,\
                            slideLen=slideLen,\
                            surroLoader=surroLoader)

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
            modelWin=False,\
            dataWin=False,\
            attAmpRatio=1e-7,\
            attType='random',\
            slideLen=100,\
            seqLen=500,\
            inputLen=0,\
            surroLoader=None):
    
    # get predictions from network
    dSampRatio = int(dSampSurro/dSampTarget)
    device = modelTarget.device
    modelTarget.eval()
    pred_l  = []
    label_l = []

    if attType == 'whiteFGM':
        modelTarget.train()
    elif attType == 'blackFGM' or attType == 'univFGM':
        modelSurro.train()
    elif attType == 'BC':
        modelSurro.eval()

    if attType == 'univFGM':        
        labelList = list()
        lenList = list()
        for batch in surroLoader:
            batchInput, batchLabel = batch
            for input, label in zip(batchInput, batchLabel):
                labelList.append(label.item())
                lenList.append(input.size(0))
        
        classList = set(labelList)
        longestLenList = [0] * (max(classList)+1)
        avgAttSigList = [0] * (max(classList)+1)
        for classElem in classList:
            longestLenList[classElem] = max([lenList[i] for i in range(len(lenList)) if labelList[i] == classElem])
            avgAttSigList[classElem] = torch.zeros(1, longestLenList[-1], batchInput.shape[-1], device=device)
            # longestLenList.append(max([lenList[i] for i in range(len(lenList)) if labelList[i] == classElem]))
            # avgAttSigList.append(torch.zeros(1, longestLenList[-1], batchInput.shape[-1], device=device))
        
        for batch in surroLoader:
            batchInput, batchLabel = batch
            batchLabel = batchLabel.to(device)
            attSigBatch = getFGM(batchInput, batchLabel, modelSurro)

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
        if dataWin:
            batchInput = batch['input'].to(device)
            batchLabel = batch['label'].to(device)
        else:
            if len(batch) == 2:
                batchInput, batchLabel = batch
            elif len(batch) == 3:
                batchInput, batchLabel, _ = batch
            batchLabel = batchLabel.to(device)

        if modelWin and not dataWin:
            batchInput_ = batchInput
            batchInput = torch.from_numpy(signal.resample_poly(\
                batchInput.cpu(), 1, dSampRatio, axis=1)).to(device)

        if attType != 'BC' and attType != 'GAIL':
            batchInput = batchInput[:, inputLen:, :]
            batchInputFlatten = batchInput.view(batchInput.shape[0], -1)
            batchInput = (torch.div(batchInputFlatten,\
                        LA.norm(batchInputFlatten, dim=1).unsqueeze(1)) *\
                        batchInput.shape[1]).view(batchInput.shape)

        if attType == 'random':
            attSig = torch.randn(batchInput.shape, device=device)
        elif attType == 'whiteFGM' or attType == 'blackFGM':
            if attType == 'whiteFGM':
                attSig = getFGM(batchInput, batchLabel, modelTarget)
            elif attType == 'blackFGM':
                attSig = getFGM(batchInput, batchLabel, modelSurro)
                
        elif attType == 'univFGM':
            attSig = torch.from_numpy(\
                signal.resample_poly(\
                avgAttSigList[batchLabel.item()].cpu(),\
                batchInput.size(1),\
                longestLenList[batchLabel.item()],\
                axis=1)).to(device)
            # print(attSig.shape, batchInput.shape)
            # should be checked if it can handle batchSize > 1

        elif attType == 'BC':
            # print(batchInput.shape, end=' ')
            batchInputBC = torch.stack([batchInput[0, i:i+inputLen, :]\
                        for i in range(batchInput.shape[1]-inputLen)], dim=0)
            attSig = modelSurro(batchInputBC).unsqueeze(0)
            batchInput = batchInput[:, inputLen:, :]
            batchInputFlatten = batchInput.view(batchInput.shape[0], -1)
            batchInput = (torch.div(batchInputFlatten,\
                        LA.norm(batchInputFlatten, dim=1).unsqueeze(1)) *\
                        torch.numel(batchInput) / batchInput.shape[-1])\
                        .view(batchInput.shape)
            
        elif attType == 'GAIL':
            obsData = torch.squeeze(torch.cat([batchInput[:, i:(i + batchInput.shape[1] - inputLen), :]\
                        for i in range(inputLen)], dim=2))
            attSig = torch.unsqueeze(modelSurro(obsData), 0)
            # print(batchInput.shape, obsData.shape, attSig.shape)
            batchInput = batchInput[:, inputLen:, :]
            batchInputFlatten = batchInput.view(batchInput.shape[0], -1)
            batchInput = (torch.div(batchInputFlatten,\
                        LA.norm(batchInputFlatten, dim=1).unsqueeze(1)) *\
                        torch.numel(batchInput) / batchInput.shape[-1])\
                        .view(batchInput.shape)
        
        if remoteAtt:
            attSig = getAdvMIMO(batchInput, attSig, device)
            if modelWin and dataWin:
                LTF = torch.ones(batchInput.shape, device=device)
                attSigNorm = attAmpRatio *\
                    torch.mul(LA.norm(LTF.view(batchInput.shape[0], -1), dim=1)\
                              .unsqueeze(1).unsqueeze(2),\
                    torch.div(attSig, LA.norm(attSig.view(batchInput.shape[0], -1), dim=1)\
                              .unsqueeze(1).unsqueeze(2)))
            elif modelWin and not dataWin:
                # batchInput = torch.empty((0, seqLen, batchInput_.shape[-1])).to(device)
                LTF_ = torch.ones(batchInput_.shape, device=device)
                attSig_ = torch.from_numpy(signal.resample_poly(\
                    attSig.detach().cpu(), batchInput_.shape[1], attSig.shape[1], axis=1)).to(device)
                attSigNorm_ = attAmpRatio *\
                    LA.norm(LTF_.view(batchInput.shape[0], -1)) *\
                    torch.div(attSig_, LA.norm(attSig_.view(batchInput.shape[0], -1)))

                batchInput = torch.empty((0, seqLen, batchInput_.shape[-1])).to(device)
                attSigNorm = torch.empty((0, seqLen, attSigNorm_.shape[-1])).to(device)
                for i in range(inputLen, batchInput_.shape[1]-seqLen, slideLen):
                    batchInput = torch.cat((batchInput, batchInput_[:, i:i+seqLen, :]), 0)
                    attSigNorm = torch.cat((attSigNorm, attSigNorm_[:, i:i+seqLen, :]), 0)
                LTF = torch.ones(batchInput.shape, device=device)
                # print(batchInput.shape, LTF.shape, attSigNorm_.shape, attSigNorm.shape)
                # print(LA.norm(batchInput.view(batchInput.shape[0], -1), dim=1)[:5],\
                #       LA.norm(LTF.view(batchInput.shape[0], -1), dim=1)[:5],\
                #       LA.norm(attSigNorm_.view(batchInput.shape[0], -1), dim=1)[:5])

                if batchInput.shape[0] == 0:
                    continue
                batchInputFlatten = batchInput.view(batchInput.shape[0], -1)
                batchInput = (torch.div(batchInputFlatten,\
                            LA.norm(batchInputFlatten, dim=1).unsqueeze(1)) *\
                            batchInput.shape[1]).view(batchInput.shape)
                batchLabel = batchLabel * torch.ones(batchInput.shape[0], device=device)

            else:
                LTF = torch.ones(batchInput.shape, device=device)
                if attType == 'GAIL' or attType == 'BC':
                    attSigNorm = getRealAdv(attSig, attAmpRatio, device).unsqueeze(0)
                else:
                    attSigNorm = attAmpRatio *\
                        LA.norm(LTF.view(batchInput.shape[0], -1)) *\
                        torch.div(attSig, LA.norm(attSig.view(batchInput.shape[0], -1)))
                # print(batchInput.shape, attSig.shape, attSigNorm.shape)
            # print(batchInput.shape, LA.norm(batchInput.view(batchInput.shape[0], -1), dim=1)[:5])
            # print(LA.norm(LTF.view(batchInput.shape[0], -1), dim=1)[:5])
            # print(LA.norm(attSigNorm.view(batchInput.shape[0], -1), dim=1)[:5])
            batchInput = torch.mul(batchInput, (LTF+attSigNorm))

        else: # only supports modelWin=dataWin=False
            inputFlatten = batchInput.view(batchInput.shape[0], -1)
            attSig = attSig.view(batchInput.shape[0], -1)
            attSigNorm = torch.mul(torch.div(attSig,\
                LA.norm(attSig, dim=1).unsqueeze(1)),\
                (LA.norm(inputFlatten, dim=1) * attAmpRatio).unsqueeze(1))
            inputAttSigFlatten = inputFlatten + attSigNorm
            batchInput = inputAttSigFlatten.view(batchInput.shape)
            # print(batchInput.shape, LA.norm(inputFlatten), LA.norm(attSigNorm))
        
        # print(batchInput.shape, LA.norm(batchInput[0, :, :].view(batchInput[0, :, :].shape[0], -1)))            
        outputs = modelTarget(batchInput)
        pred_l.extend(outputs.detach().max(dim=1).indices.cpu().tolist())
        label_l.extend(batchLabel.cpu().tolist())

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