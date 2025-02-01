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
    def __init__(self, dataDict, device, normalize=True, nSubC=30, nRX=3, padLen=0, noiseAmpRatio=0.0):
        self.device = device
        self.obs = dataDict['obs'] # using IQ sample value
        self.FGM = dataDict['FGM']
        self.labels = dataDict['label'].long()
        self.normalize = normalize
        self.nSubC = nSubC
        self.nRX = nRX
        self.noiseAmpRatio = noiseAmpRatio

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
                (LA.norm(FGM).to(self.device) * self.nSubC * self.nRX) * self.noiseAmpRatio
        label = self.labels[idx].clone().detach()
        
        return {'obs': obs, 'label': label, 'FGM': FGM}

class CSIDataset(Dataset):
    def __init__(self, dataDict, device, normalize=False, nSubC=1, nRX=1, padLen=0):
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

        # print('what', data.shape)
        data = data[self.padLen:, :]
        if self.normalize:
            data = data * torch.numel(data) /\
                (LA.norm(data) * self.nSubC * self.nRX)
        # print(LA.norm(data))

        label = torch.tensor(self.labels[idx], device=self.device).long()
        # print('getitem', data.shape)
        return {'input': data, 'label': label}


def getMIMONoise(batchInput, noise, device):
    nRX = 3
    batchInputNRX = torch.Tensor().to(device)
    noiseNRX = torch.Tensor().to(device)
    for iRX in range(nRX):
        batchInputRX = torch.unsqueeze(batchInput[:, :, iRX::nRX], 3)
        noiseRX = torch.unsqueeze(noise[:, :, iRX::nRX], 3)
        
        noiseNRX = torch.cat((noiseNRX, noiseRX), 3)
        batchInputNRX = torch.cat((batchInputNRX, batchInputRX), 3)
    
    noiseCoeffMIMO = torch.div(torch.mul(batchInputNRX, noiseNRX).sum(dim=3), (torch.square(batchInputNRX).sum(dim=3)+1e-9))
    for iRX in range(nRX):
        noise[:, :, iRX::nRX] = torch.mul((noiseCoeffMIMO-1), batchInput[:, :, iRX::nRX])

    return noise


def getAcc(loader, modelTarget, modelSurro, dSampTarget, dSampSurro,\
        varLen=False, dataWin=False, noiseAmpRatio = 0.0, noiseType = 'random',\
        seqLen=1000, trLoader=None):
    '''
    get accuracy from predictions
    '''
    pred_l,label_l = getPreds(loader,\
                            modelTarget,\
                            modelSurro,\
                            dSampTarget,\
                            dSampSurro,\
                            varLen,\
                            dataWin=dataWin,\
                            noiseAmpRatio=noiseAmpRatio,\
                            noiseType=noiseType,\
                            seqLen=seqLen,\
                            trLoader=trLoader)

    correct = 0.
    for pred, label in zip(pred_l,label_l):
        # print(pred_l, label_l)
        correct += (pred==label)

    return correct/len(pred_l)


def getPreds(loader, modelTarget, modelSurro, dSampTarget, dSampSurro,\
            varLen=True, dataWin=False, noiseAmpRatio=0.000001, noiseType='random',\
            slideLen=200, seqLen=1000, print_time=False, trLoader=None, inputLenTime=5):
    nRX = 3
    # get predictions from network
    dSampRatio = int(dSampSurro/dSampTarget)
    device = modelTarget.device
    modelTarget.eval()
    pred_l  = []
    label_l = [] 
    
    if noiseType == 'FGM':
        modelSurro.train()
    elif noiseType == 'Univ':
        modelSurro.train()
        nClass = 0
        for batch in trLoader:
            batchInput, batchLabel = batch
            if batchLabel.item() > nClass:
                nClass = batchLabel.item()
        nClass = nClass+1

        avgNoiseList = [None] * nClass
        longestLenList = [0] * nClass
        for batch in trLoader:
            batchInput, batchLabel = batch
            if longestLenList[batchLabel.item()] < batchInput.size(1):
                longestLenList[batchLabel.item()] = batchInput.size(1)
                
        for i in range(nClass):
            avgNoiseList[i] = torch.zeros(1, longestLenList[i], batchInput.shape[-1], device=device)
    elif noiseType == 'BC' or noiseType == 'GAIL':
        modelSurro.eval()

    start = time.time()
    if noiseType == 'Univ':
        tsLoader = trLoader
    else:
        tsLoader = loader
    for batch in tsLoader:
        if dataWin:
            batchInput = batch['input']
            batchLabel = batch['label']
        else:
            batchInput, batchLabel = batch

        batchLabel = batchLabel.to(device)
        if dSampRatio != 1:
            batchInput = torch.from_numpy(signal.resample_poly(batchInput.cpu(), 1, dSampRatio, axis=1)).to(device)

        inputFlatten = batchInput.view(batchInput.shape[0], -1)
        noiseAmp = LA.norm(inputFlatten, dim=1) * noiseAmpRatio
        if noiseType == 'random':
            noise = torch.randn(batchInput.shape, device=device)
            # print(batchInput.shape, noise.shape)
            # noise = getMIMONoise(batchInput, noise, device)
            noise = noise.view(batchInput.shape[0], -1)
        elif noiseType == 'FGM' or noiseType == 'Univ':
            batchInput.requires_grad = True
            modelSurro.zero_grad()
            loss = nn.CrossEntropyLoss()
            loss = loss(modelSurro(batchInput), batchLabel)
            loss.backward()
            noise = batchInput.grad.data
            if noiseType == 'FGM':
                noise = getMIMONoise(batchInput, noise, device)
            # print(noise)
            noise = noise.view(batchInput.shape[0], -1)
        elif noiseType == 'BC':
            batchSurroInput = torch.Tensor().to(device)
            for i in range(0, batchInput.shape[1]):
                if i+inputLenTime > batchInput.shape[1]-1:
                    break
                targetInput = batchInput[:, i:i+inputLenTime, :]
                targetInput = targetInput * torch.numel(targetInput) /\
                    (LA.norm(targetInput) * targetInput.shape[-1])
                batchSurroInput = torch.cat((batchSurroInput, targetInput), dim=0)
            noise = torch.unsqueeze(modelSurro(batchSurroInput), 0)
            batchInput = batchInput[:, inputLenTime:, :]
            noise = getMIMONoise(batchInput, noise, device)

            inputFlatten = batchInput.view(batchInput.shape[0], -1)
            noise = noise.view(batchInput.shape[0], -1)
        elif noiseType == 'GAIL':
            batchSurroInput = torch.Tensor().to(device)
            for i in range(0, inputLenTime):
                targetInput = batchInput[:, i:i+(batchInput.shape[1]-inputLenTime), :]
                # targetInput = targetInput * torch.numel(targetInput) /\
                #     (LA.norm(targetInput) * targetInput.shape[-1])
                batchSurroInput = torch.cat((batchSurroInput, targetInput), dim=2)
            
            distb = modelSurro(FloatTensor(batchSurroInput))
            noise = distb.sample()
            batchInput = batchInput[:, inputLenTime:, :]
            # print(batchInput.shape, noise.shape)
            noise = getMIMONoise(batchInput, noise, device)
            # print(noise.shape, noiseNRX.shape, batchInput.shape, batchInputNRX.shape, noiseCoeffMIMO.shape)

            inputFlatten = batchInput.view(batchInput.shape[0], -1)
            noise = noise.view(batchInput.shape[0], -1)
        
        if noiseType == 'Univ':
            noise = torch.mul(torch.div(noise, LA.norm(noise, dim=1).unsqueeze(1)),\
                noiseAmp.unsqueeze(1))

            noise = noise.view(batchInput.shape)
            noise = torch.from_numpy(signal.resample_poly(\
                noise.cpu(), longestLenList[batchLabel.item()], noise.shape[1], axis=1)).to(device)
            avgNoiseList[batchLabel.item()] += noise

        else:
            if varLen:
                noise = torch.mul(torch.div(noise, LA.norm(noise, dim=1).unsqueeze(1)),\
                    noiseAmp.unsqueeze(1))
                inputNoiseFlatten = inputFlatten + noise
                batchInput = inputNoiseFlatten.view(batchInput.shape)
                batchTargetLabel = batchLabel
            else:
                # batchInput = inputFlatten.view(batchInput.shape)
                batchInputUpSamp = torch.from_numpy(signal.resample_poly(batchInput.detach().cpu(), dSampRatio, 1, axis=1)).to(device)
                if batchInputUpSamp.shape[1] < seqLen:
                    continue

                batchTargetInput = torch.Tensor().to(device)
                noise = noise.view(batchInput.shape)
                noiseUpSamp = torch.from_numpy(signal.resample_poly(noise.detach().cpu(), dSampRatio, 1, axis=1)).to(device)
                # print(batchInputUpSamp.shape, noiseUpSamp.shape, dSampRatio)
                noiseTargetInput = torch.Tensor().to(device)
                for i in range(0, batchInputUpSamp.shape[1], slideLen):
                    if i+seqLen > batchInputUpSamp.shape[1]:
                        break
                    targetInput = batchInputUpSamp[:, i:i+seqLen, :]
                    targetInput = targetInput * torch.numel(targetInput) /\
                        (LA.norm(targetInput) * targetInput.shape[-1]) / (batchInputUpSamp.shape[0]**0.5)
                    batchTargetInput = torch.cat((batchTargetInput, targetInput), dim=0)

                    targetNoise = noiseUpSamp[:, i:i+seqLen, :]
                    targetNoise = targetNoise * torch.numel(targetNoise) /\
                        (LA.norm(targetNoise) * targetNoise.shape[-1]) * noiseAmpRatio

                    noiseTargetInput = torch.cat((noiseTargetInput, targetNoise), dim=0)
                # print(LA.norm(batchTargetInput[0, :, :]).item(), LA.norm(noiseTargetInput[0, :, :]).item())
                batchTargetLabel = batchLabel * torch.ones(batchTargetInput.shape[0]).to(device)
                batchInput = batchTargetInput + noiseTargetInput

            outputs = modelTarget(batchInput)

            pred_l.extend(outputs.detach().max(dim=1).indices.cpu().tolist())
            label_l.extend(batchTargetLabel.cpu().tolist())
    
    if noiseType == 'Univ':
        for batch in loader:
            batchInput, batchLabel = batch
            batchLabel = batchLabel.to(device)
            # if dSampRatio != 1:
            #     batchInput = torch.from_numpy(signal.resample_poly(batchInput.cpu(), 1, dSampRatio, axis=1)).to(device)

            if varLen:
                inputFlatten = batchInput.view(batchInput.shape[0], -1)
                noiseAmp = LA.norm(inputFlatten, dim=1) * noiseAmpRatio
                noise = torch.from_numpy(signal.resample_poly(\
                    avgNoiseList[batchLabel.item()].cpu(), batchInput.shape[1], longestLenList[batchLabel.item()], axis=1)).to(device)
                noise = getMIMONoise(batchInput, noise, device)
                noise = noise.view(batchInput.shape[0], -1)
                noise = torch.mul(torch.div(noise, LA.norm(noise, dim=1).unsqueeze(1)),\
                            noiseAmp.unsqueeze(1))
                # print(LA.norm(inputFlatten).item(), LA.norm(noise).item())
                inputNoiseFlatten = inputFlatten + noise
                batchInput = inputNoiseFlatten.view(batchInput.shape)
                batchTargetLabel = batchLabel
                # print(batchInput.shape, LA.norm(inputFlatten).item(), LA.norm(noise).item())

            else:
                if batchInput.shape[1] < seqLen:
                    continue
                
                batchTargetInput = torch.Tensor().to(device)
                # noiseAmp = LA.norm(batchInput.view(batchInput.shape[0], -1), dim=1) * noiseAmpRatio
                # print(batchInput.shape, longestLenList[batchLabel.item()])
                noise = torch.from_numpy(signal.resample_poly(\
                    avgNoiseList[batchLabel.item()].cpu(), batchInput.shape[1], longestLenList[batchLabel.item()], axis=1)).to(device)
                noise = getMIMONoise(batchInput, noise, device)
                noiseTargetInput = torch.Tensor().to(device)
                for i in range(0, batchInput.shape[1], slideLen):
                    if i+seqLen > batchInput.shape[1]:
                        break
                    targetInput = batchInput[:, i:i+seqLen, :]
                    targetInput = targetInput * torch.numel(targetInput) /\
                        (LA.norm(targetInput) * targetInput.shape[-1])
                    batchTargetInput = torch.cat((batchTargetInput, targetInput), dim=0)

                    targetNoise = noise[:, i:i+seqLen, :]
                    targetNoise = targetNoise * torch.numel(targetNoise) /\
                        (LA.norm(targetNoise) * targetNoise.shape[-1]) * noiseAmpRatio
                    noiseTargetInput = torch.cat((noiseTargetInput, targetNoise), dim=0)

                batchTargetLabel = batchLabel * torch.ones(batchTargetInput.shape[0]).to(device)
                batchInput = batchTargetInput + noiseTargetInput
                # print(batchInput.shape, LA.norm(batchTargetInput).item(), LA.norm(noiseTargetInput).item())
    
            outputs = modelTarget(batchInput)

            pred_l.extend(outputs.detach().max(dim=1).indices.cpu().tolist())
            label_l.extend(batchTargetLabel.cpu().tolist())
        
    if print_time:
        end = time.time()
        print('time per example:', (end-start)/len(label_l))
    
    return pred_l, label_l



def getPredsWin(loader, modelTarget, modelSurro, dSampTarget, dSampSurro,\
             varLen=False, noiseAmpRatio = 0.0, noiseType = 'random', print_time = False):
    # get predictions from network
    device = modelTarget.device
    modelTarget.eval()
    pred_l   = []
    label_l = [] 
    
    if noiseType == 'FGM':
        modelSurro.train()
    elif noiseType == 'Univ':
        modelSurro.train()
        nClass = 0
        for batch in loader:
            if varLen:
                # batchInput, batchLabel, batchFGM = batch
                batchInput, batchLabel = batch
                if batchLabel.item() > nClass:
                    nClass = batchLabel.item()
            else:
                batchInput = batch['input']
                batchLabel = batch['label']
                if torch.max(batchLabel) > nClass:
                    nClass = torch.max(batchLabel).item()
        nClass = nClass+1

        avgNoiseList = [None] * nClass
        longestLenList = [0] * nClass
        for batch in loader:
            if varLen:
                # batchInput, batchLabel, batchFGM = batch
                batchInput, batchLabel = batch
                if longestLenList[batchLabel.item()] < batchInput.size(1):
                    longestLenList[batchLabel.item()] = batchInput.size(1)
            else:
                batchInput = batch['input']
                batchLabel = batch['label']
            # nDataList[batchLabel.item()] += 1
        
        if varLen:
            for i in range(nClass):
                avgNoiseList[i] = torch.zeros(1, longestLenList[i], batchInput.shape[-1], device=device)

    start = time.time()
    for batch in loader:
        if varLen:
            # batchInput, batchLabel, batchFGM = batch
            batchInput, batchLabel = batch
        else:
            batchInput = batch['input']
            batchLabel = batch['label']
        batchLabel = batchLabel.to(device)
    
        inputFlatten = batchInput.view(batchInput.shape[0], -1)
        noiseAmp = LA.norm(inputFlatten, dim=1) * noiseAmpRatio
        if noiseType == 'random':
            noise = torch.randn(inputFlatten.shape, device=device)
        elif noiseType == 'FGM' or noiseType == 'Univ':
            batchInput.requires_grad = True
            modelSurro.zero_grad()
            loss = nn.CrossEntropyLoss()
            loss = loss(modelSurro(batchInput), batchLabel)
            loss.backward()
            noise = (batchInput.grad.data).view(batchInput.shape[0], -1)
                    
        noise = torch.mul(torch.div(noise, LA.norm(noise, dim=1).unsqueeze(1)),\
                            noiseAmp.unsqueeze(1))
        
        if noiseType == 'Univ':
            noise = noise.view(batchInput.shape)
            noise = torch.from_numpy(signal.resample_poly(\
                noise.cpu(), longestLenList[batchLabel.item()], noise.shape[1], axis=1)).to(device)
            avgNoiseList[batchLabel.item()] += noise
        else:
            inputNoiseFlatten = inputFlatten + noise
            batchInput = inputNoiseFlatten.view(batchInput.shape)
            # print(LA.norm(batchInput).item(), LA.norm(inputFlatten).item(), LA.norm(noise).item())
            # print(LA.norm(batchInput[0, :, :]).item())
            outputs = modelTarget(batchInput)

            pred_l.extend(outputs.detach().max(dim=1).indices.cpu().tolist())
            label_l.extend(batchLabel.cpu().tolist())
    
    if noiseType == 'Univ':
        for batch in loader:
            if varLen:
                # batchInput, batchLabel, batchFGM = batch
                batchInput, batchLabel = batch
            else:
                batchInput = batch['input']
                batchLabel = batch['label']
            batchLabel = batchLabel.to(device)
            inputFlatten = batchInput.view(batchInput.shape[0], -1)
            noiseAmp = LA.norm(inputFlatten, dim=1) * noiseAmpRatio
            noise = torch.from_numpy(signal.resample_poly(\
                avgNoiseList[batchLabel.item()].cpu(), batchInput.shape[1], longestLenList[batchLabel.item()], axis=1)).to(device)
            noise = noise.view(batchInput.shape[0], -1)
            
            noise = torch.mul(torch.div(noise, LA.norm(noise, dim=1).unsqueeze(1)),\
                        noiseAmp.unsqueeze(1))
            
            inputNoiseFlatten = inputFlatten + noise
            batchInput = inputNoiseFlatten.view(batchInput.shape)
            outputs = modelTarget(batchInput)

            pred_l.extend(outputs.detach().max(dim=1).indices.cpu().tolist())
            label_l.extend(batchLabel.cpu().tolist())
        
    if print_time:
        end = time.time()
        print('time per example:', (end-start)/len(label_l))

    return pred_l, label_l



def getPredsGAIL(obs, noises, labels, model, noiseAmpRatio=0.0, padLen=0, print_time = False):
    # get predictions from network
    device = model.device
    model.eval()
    pred_l   = []
    label_l = [] 
    
    # start = time.time()
    for ob, noise, label in zip(obs, noises, labels):
        # print("ob", ob.shape, "noise", noise.shape)
        obWoPad = ob[padLen:, :]
        # print('obWoPad:', obWoPad.shape, 'noise:', noise.shape, noiseAmpRatio)
        obFlatten = torch.flatten(obWoPad)
        noiseAmp = LA.norm(obFlatten) * noiseAmpRatio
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