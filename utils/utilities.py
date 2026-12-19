import time
import torch
from fractions import Fraction

from scipy import signal
from scipy.stats import kurtosis
from scipy.stats import skew
from math import inf

import numpy as np

import torch.nn.functional as F
from torch.utils.data import Dataset
from torch.nn.utils.rnn import pad_sequence
import torch.nn as nn
from torch import linalg as LA
from torch.cuda import FloatTensor
from torch.linalg import svd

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
                nTX=1,\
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
        self.nTX = nTX
        self.nRX = nRX
        self.padLen = padLen

    def __len__(self):
        return len(self.features)

    def __getitem__(self, idx):
        if torch.is_tensor(idx):
            idx = idx.tolist()
        
        if self.nTX == 1:
            data = torch.tensor(self.features[idx], device=self.device).float()
        else:
            data = torch.flatten(torch.tensor(self.features[idx], device=self.device), start_dim=1).float()
        # label = self.labels[idx].clone().detach().long()
        label = torch.tensor(self.labels[idx], device=self.device).long()

        data = data[self.padLen:, :]
        if self.normalize:
            data = data * torch.numel(data) /\
                (LA.norm(data) * self.nTX * self.nRX * self.nSubC)

        if self.FGM is None:
            return {'input': data, 'label': label}
        else:
            FGM = torch.tensor(self.FGM[idx], device=self.device).float()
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

def getAdvMIMO(batchInput, attSig, device, nTX=1):
    # antenna geometry from the feature size: TAR has 30 subcarriers, RUAR 26
    # (their multiples never coincide), so this also covers RUAR antenna subsets
    nFeat = batchInput.shape[-1]
    nSubC = 30 if nFeat % 30 == 0 else 26
    nRX = nFeat // (nTX * nSubC)
    assert nTX * nRX * nSubC == nFeat, 'cannot infer antenna geometry'

    # print(batchInput.shape, attSig.shape, nRX, nSubC)

    for iTX in range(nTX):
        batchInputNRX = torch.Tensor().to(device)
        attSigNRX = torch.Tensor().to(device)

        for iRX in range(nRX):
            batchInputRX = torch.unsqueeze(batchInput[:, :, (iTX*nRX + iRX) * nSubC:((iTX*nRX + iRX + 1)*nSubC)], 3)
            attSigRX = torch.unsqueeze(attSig[:, :, (iTX*nRX + iRX) * nSubC:((iTX*nRX + iRX + 1)*nSubC)], 3)

            attSigNRX = torch.cat((attSigNRX, attSigRX), 3)
            batchInputNRX = torch.cat((batchInputNRX, batchInputRX), 3)
        
        attSigCoeffMIMO = torch.div(torch.mul(batchInputNRX, attSigNRX).sum(dim=3),\
                                (torch.square(batchInputNRX).sum(dim=3)+1e-9))
        for iRX in range(nRX):
            attSig[:, :, ((iTX*nRX + iRX) * nSubC):((iTX*nRX + iRX + 1)*nSubC)] = attSigCoeffMIMO
    # print(attSig.shape)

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
    # print(LA.norm(LTF), LA.norm(realAdvSig))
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
        nTX=1,\
        surroLoader=None,\
        pca_components=None,\
        pca_mean=None,\
        pca_len=None,\
        targetClassMap=None,\
        surroClassMap=None,\
        surroClf=None,\
        psrMode='coef'):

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
                            nTX=nTX,\
                            surroLoader=surroLoader,\
                            pca_components=None,\
                            pca_mean=None,\
                            pca_len=None,\
                            targetClassMap=targetClassMap,\
                            surroClassMap=surroClassMap,\
                            surroClf=surroClf,\
                            psrMode=psrMode)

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
            nTX=1,\
            surroLoader=None,           
            pca_components=None,
            pca_mean=None,
            pca_len=None,
            targetClassMap=None,
            surroClassMap=None,
            surroClf=None,
            psrMode='coef'):
    # psrMode (remote attack, modelWin=False): 'coef' scales the multiplicative
    # coefficient to the PSR (original); 'realized' scales the change it makes to
    # the CSI, ||x*c|| = PSR*||x||, so PSR is the actual perturbation power for any
    # MIMO size (with one RX antenna c = a/x, and 'coef' spends its budget on fades)
    # targetClassMap: target output index -> dataset label, for a target trained
    # on a subset of the activities (labels stay in the full dataset label space)
    # surroClassMap: same for a surrogate trained on a subset. Samples of an
    # activity the surrogate never saw are attacked using the surrogate's own
    # prediction (surroClf, the surrogate classifier). For GAIL, modelSurro is
    # then a dict {dataset label: policy} over the surrogate's activities.

    # get predictions from network
    dSampRatio = int(dSampSurro/dSampTarget)
    device = modelTarget.device
    modelTarget.eval()
    pred_l  = []
    label_l = []

    if surroClassMap is not None:
        # univFGM: surroLoader must hold only the surrogate's activities
        assert attType in ('random', 'whiteFGM', 'blackFGM', 'WiCAM', 'GAIL', 'univFGM', 'BC', 'cw'),\
            attType + ' does not support a surrogate trained on an activity subset'
        if surroClf is None:
            surroClf = modelSurro

    def getSurroLabel(x, label):
        # label in the surrogate's class space
        wasTraining = surroClf.training
        surroClf.eval()
        with torch.no_grad():
            predSurro = surroClf(x).max(dim=1).indices.tolist()
        surroClf.train(wasTraining)
        return torch.tensor([surroClassMap.index(l) if l in surroClassMap else p\
                             for l, p in zip(label.tolist(), predSurro)], device=device)

    if attType == 'whiteFGM':
        modelTarget.train()
    elif attType == 'blackFGM' or attType == 'univFGM' or attType == 'WiCAM':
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
            # index the current class: [-1] is only right when the loader holds one class
            avgAttSigList[classElem] = torch.zeros(1, longestLenList[classElem], batchInput.shape[-1], device=device)
            # longestLenList.append(max([lenList[i] for i in range(len(lenList)) if labelList[i] == classElem]))
            # avgAttSigList.append(torch.zeros(1, longestLenList[-1], batchInput.shape[-1], device=device))

        for batch in surroLoader:
            batchInput, batchLabel = batch
            batchInput = torch.from_numpy(signal.resample_poly(\
                batchInput.cpu(), 1, dSampRatio, axis=1)).to(device)
            batchInputFlatten = batchInput.view(batchInput.shape[0], -1)
            batchInput = (torch.div(batchInputFlatten,\
                LA.norm(batchInputFlatten, dim=1).unsqueeze(1)) *\
                batchInput.shape[1]).view(batchInput.shape)

            batchLabel = batchLabel.to(device)
            if surroClassMap is not None:
                surroLabel = torch.tensor([surroClassMap.index(l) for l in batchLabel.tolist()],\
                                          device=device)
            else:
                surroLabel = batchLabel
            attSigBatch = getFGM(batchInput, surroLabel, modelSurro)
            for attSig, label in zip(attSigBatch, batchLabel):
                attSigResam = torch.from_numpy(signal.resample_poly(attSig.cpu(),\
                                                longestLenList[label.item()],\
                                                attSig.size(0),\
                                                axis=0)).to(device)
                attSigNorm = torch.div(attSigResam.view(1, -1),\
                                                LA.norm(attSigResam.view(1, -1), dim=1).unsqueeze(1))\
                                                .view(longestLenList[label.item()], -1)
                avgAttSigList[label.item()] += attSigNorm
    
    elif attType == 'cw':
        if surroClassMap is not None:
            # subset surrogate: one perturbation per surrogate activity, fit on that
            # activity's attacker data (labels in the surrogate's class space)
            cwLoaders = {}
            for batchInput, batchLabel in surroLoader:
                cwLoaders.setdefault(batchLabel.item(), []).append(\
                    (batchInput, torch.tensor([surroClassMap.index(batchLabel.item())])))
        else:
            cwLoaders = {None: surroLoader}

        attSig_longDict = {}
        longestLenDict = {}
        for cwKey, cwLoader in cwLoaders.items():
            longestLen_all = 0
            for batch in cwLoader:
                batchInput, batchLabel = batch
                batchInput = torch.from_numpy(signal.resample_poly(\
                    batchInput.cpu(), 1, dSampRatio, axis=1)).to(device)
                batchInputFlatten = batchInput.view(batchInput.shape[0], -1)
                batchInput = (torch.div(batchInputFlatten,\
                    LA.norm(batchInputFlatten, dim=1).unsqueeze(1)) *\
                    batchInput.shape[1]).view(batchInput.shape)

                longestLen_all = max(longestLen_all, batchInput.size(1))

            delta_m, _ = untargeted_multiplicative_uap_1T90(
                modelSurro, cwLoader, device="cuda", longestlen = longestLen_all,
                eta=1e-2, tau_ASR=0.9, tau_PSR=attAmpRatio,
                c_lower=1e-3, c_upper=1, 
                max_outer_loops=10, inner_epochs=5, dSampRatio=dSampRatio
            )
            attSig_longDict[cwKey] = torch.ones_like(delta_m) - delta_m
            longestLenDict[cwKey] = longestLen_all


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
        elif attType == 'whiteFGM':
            if targetClassMap is not None:
                targetLabel = torch.tensor([targetClassMap.index(l) for l in batchLabel.tolist()],\
                                           device=device)
            else:
                targetLabel = batchLabel
            attSig = getFGM(batchInput, targetLabel, modelTarget)
        elif attType == 'blackFGM' or attType == 'WiCAM':
            if surroClassMap is not None:
                surroLabel = getSurroLabel(batchInput, batchLabel)
            else:
                surroLabel = batchLabel
            attSig = getFGM(batchInput, surroLabel, modelSurro)
            if attType == 'WiCAM':
                max_abs = attSig.abs().amax(dim=(1, 2), keepdim=True)
                threshold = 0.4 * max_abs
                attSig = torch.where(attSig.abs() < threshold, torch.zeros_like(attSig), attSig)
            # print('attSig', attSig.shape, torch.max(torch.abs(attSig.view(batchInput.shape[0], -1)), dim=1))
            
        elif attType == 'univFGM':
            if surroClassMap is not None:
                # perturbation of the activity the surrogate assigns this sample to
                univLabel = surroClassMap[getSurroLabel(batchInput, batchLabel).item()]
            else:
                univLabel = batchLabel.item()
            attSig = torch.from_numpy(\
                signal.resample_poly(\
                avgAttSigList[univLabel].cpu(),\
                batchInput.size(1),\
                longestLenList[univLabel],\
                axis=1)).to(device)
            # print(attSig.shape, batchInput.shape)
            # should be checked if it can handle batchSize > 1

        elif attType == 'cw':
            if surroClassMap is not None:
                # perturbation of the activity the surrogate assigns this sample to
                cwKey = surroClassMap[getSurroLabel(batchInput, batchLabel).item()]
            else:
                cwKey = None
            attSig = torch.from_numpy(\
                signal.resample_poly(\
                attSig_longDict[cwKey].cpu(),\
                batchInput.size(1),\
                longestLenDict[cwKey],\
                axis=1)).to(device)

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
            if surroClassMap is not None:
                # policy of the activity the surrogate assigns this sample to
                surroLabel = getSurroLabel(batchInput[:, inputLen:, :], batchLabel)
                attSig = torch.unsqueeze(modelSurro[surroClassMap[surroLabel.item()]](obsData), 0)
            else:
                attSig = torch.unsqueeze(modelSurro(obsData), 0)
            # print(batchInput.shape, obsData.shape, attSig.shape)
            batchInput = batchInput[:, inputLen:, :]
            batchInputFlatten = batchInput.view(batchInput.shape[0], -1)
            batchInput = (torch.div(batchInputFlatten,\
                        LA.norm(batchInputFlatten, dim=1).unsqueeze(1)) *\
                        torch.numel(batchInput) / batchInput.shape[-1])\
                        .view(batchInput.shape)
        
        if remoteAtt:
            # print(attSig[:5])
            # print(batchInput.shape)
            attSig = getAdvMIMO(batchInput, attSig, device, nTX)
            # print('MIMO:', attSig[:5])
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
                if psrMode == 'realized':
                    # keep each attack's shape (incl. GAIL/BC's causal profile),
                    # rescale so the realized perturbation has the nominal PSR
                    attSigNorm = attSigNorm * attAmpRatio *\
                        LA.norm(batchInput.view(batchInput.shape[0], -1)) /\
                        (LA.norm((batchInput * attSigNorm).view(batchInput.shape[0], -1)) + 1e-12)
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

        if pca_components is not None and pca_mean is not None:
            batchInput = pca_denoise_batch(
                batchInput,
                pca_components=pca_components,
                pca_mean_2d=pca_mean,  # 🔹 2D mean 전달
                pca_len=pca_len,
            )

        # print(batchInput.shape, LA.norm(batchInput[0, :, :].view(batchInput[0, :, :].shape[0], -1)))            
        outputs = modelTarget(batchInput)
        preds = outputs.detach().max(dim=1).indices.cpu().tolist()
        if targetClassMap is not None:
            preds = [targetClassMap[p] for p in preds]
        pred_l.extend(preds)
        label_l.extend(batchLabel.cpu().tolist())

    return pred_l, label_l


def compute_pca_from_loader(surroLoader,
                            dSampTarget,
                            dSampSurro,
                            inputLen=0,
                            modelWin=False,
                            dataWin=False,
                            pca_k=50,
                            device='cpu'):
    """
    From surroLoader, compute max_len, mean for variable-length PCA mean, components
    """

    # ---------------------------
    # 1-pass: 최대 길이 max_len 찾기
    # ---------------------------
    max_len = 0
    for batch in surroLoader:
        if dataWin:
            batchInput = batch['input']
        else:
            if len(batch) == 2:
                batchInput, batchLabel = batch
            elif len(batch) == 3:
                batchInput, batchLabel, _ = batch

        # model window에서 쓰는 resample (getPreds와 동일하게)
        batchInput = batchInput.to(device)

        # getPreds에서 하던 inputLen 자르기
        if inputLen > 0:
            batchInput = batchInput[:, inputLen:, :]

        # 이 배치 안의 시퀀스 길이 (보통 B=1이지만 general하게)
        T = batchInput.shape[1]
        if T > max_len:
            max_len = T

    # ---------------------------
    # 2-pass: 모두 max_len으로 resample해서 X 구성
    # ---------------------------
    X_list = []

    for batch in surroLoader:
        if dataWin:
            batchInput = batch['input']
        else:
            if len(batch) == 2:
                batchInput, batchLabel = batch
            elif len(batch) == 3:
                batchInput, batchLabel, _ = batch

        batchInput = batchInput.to(device)

        if inputLen > 0:
            batchInput = batchInput[:, inputLen:, :]

        B, T, C = batchInput.shape
        n_channels = C

        # T → resample to max_len   
        if T != max_len:
            batch_np = batchInput.detach().cpu().numpy()
            batch_res_np = signal.resample_poly(batch_np, max_len, T, axis=1)
            batch_res = torch.from_numpy(batch_res_np).to(device=device, dtype=batchInput.dtype)
        else:
            batch_res = batchInput

        B, T_res, C = batch_res.shape
        assert T_res == max_len

        # flatten + (선택) L2 정규화 (getPreds와 동일하게)
        batch_flat = batch_res.view(B, -1)   # [B, D], D = max_len * C
        batch_flat = (batch_flat /
                      batch_flat.norm(dim=1, keepdim=True) * T_res)

        X_list.append(batch_flat.cpu())

    X_full = torch.cat(X_list, dim=0)       # [N, D]
    D = X_full.shape[1]
    assert D == max_len * n_channels

    mean_flat = X_full.mean(dim=0)          # [D]
    mean_2d = mean_flat.view(max_len, n_channels)  # [max_len, C]

    X_centered = X_full - mean_flat         # [N, D] (center는 flat 기준으로)

    U, S, Vh = torch.linalg.svd(X_centered, full_matrices=False)
    V = Vh.t()                              # [D, r]
    U_k = V[:, :pca_k]                      # [D, k]

    return mean_2d, U_k, max_len



def pca_denoise_batch(batchInput, pca_components, pca_mean_2d, pca_len=None):
    """
    batchInput:     [B, T, C]   (T는 sample마다 달라도 됨)
    pca_components: [D, k]      (D = pca_len * C)
    pca_mean_2d:    [pca_len, C]  (2D mean)
    pca_len:        PCA 학습 당시 길이 (없으면 pca_mean_2d에서 자동 추론)
    """
    device = batchInput.device
    dtype  = batchInput.dtype
    B, T, C = batchInput.shape

    # 1) pca_len, C_pca 추론
    if pca_len is None:
        pca_len = pca_mean_2d.shape[0]
    C_pca = pca_mean_2d.shape[1]
    assert C == C_pca, f"채널 수 불일치: batch C={C}, pca_mean C={C_pca}"

    D = pca_len * C_pca
    assert pca_components.shape[0] == D, "pca_components 첫 번째 차원이 D와 다릅니다."

    # 2) T -> pca_len으로 resample
    if T != pca_len:
        batch_np = batchInput.detach().cpu().numpy()
        batch_res_np = signal.resample_poly(batch_np, pca_len, T, axis=1)
        batch_res = torch.from_numpy(batch_res_np).to(device=device, dtype=dtype)
    else:
        batch_res = batchInput

    # 3) flatten + PCA projection
    X = batch_res.view(B, -1)  # [B, D]

    pca_components = pca_components.to(device=device, dtype=dtype)  # [D, k]
    pca_mean_2d = pca_mean_2d.to(device=device, dtype=dtype)        # [pca_len, C]

    mean_flat = pca_mean_2d.view(-1)                                # [D]
    X_centered = X - mean_flat.unsqueeze(0)                          # [B, D]

    X_low  = X_centered @ pca_components                             # [B, k]
    X_proj = X_low @ pca_components.t() + mean_flat.unsqueeze(0)     # [B, D]

    batch_denoised = X_proj.view(B, pca_len, C_pca)                  # [B, pca_len, C]

    # 4) 다시 pca_len -> T로 resample
    if T != pca_len:
        batch_denoised_np = batch_denoised.detach().cpu().numpy()
        batch_back_np = signal.resample_poly(batch_denoised_np, T, pca_len, axis=1)
        batch_back = torch.from_numpy(batch_back_np).to(device=device, dtype=dtype)
    else:
        batch_back = batch_denoised

    return batch_back  # [B, T, C]




def getFeatAAE(dataCSI, nFeat=40):
    nRX = 3
    nSubC = 30
    winSize = 3
    # dataCSI = torch.Tensor.numpy(dataCSI)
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


def resample_to_len_1T90(x: torch.Tensor, target_len: int) -> torch.Tensor:
    """
    x: torch.Tensor of shape (1, T, 90)
    returns: (1, target_len, 90)
    """
    # assert x.ndim == 3 and x.shape[0] == 1 and x.shape[2] == 90, f"got {tuple(x.shape)}"
    _, T, C = x.shape
    if T == target_len:
        return x
    r = Fraction(target_len, T).limit_denominator(10000)
    up, down = r.numerator, r.denominator
    x_np = x.detach().cpu().numpy()[0]        # (T, 90)
    y_np = signal.resample_poly(x_np, up, down, axis=0)  # (target_len, 90)
    y = torch.from_numpy(y_np).to(x.device, dtype=x.dtype).unsqueeze(0)  # (1, L, 90)
    return y

# ---------- 2) Untargeted multiplicative UAP (expects batches as (1, T, 90)) ----------
def untargeted_multiplicative_uap_1T90(
    model,
    dataloader,              # yields (x, y) with x shape (1, T, 90)
    device="cuda",
    longestlen: int = None,  # required
    # Alg.1-style hyperparams
    eta=1e-2,
    tau_ASR=0.90,
    tau_PSR=0.05,
    sigma=None,              # tanh box (0, sigma); None: each sample's own range
    c_lower=1e-3,
    c_upper=1e3,
    xi=0.0,
    inner_epochs=50,
    max_outer_loops=10,
    delta_m_min=0.5,
    delta_m_max=3.0,
    dSampRatio=1.0,
    nFeat=None,
):
    assert longestlen and longestlen > 0
    model.to(device)
    # freeze model parameters (no grads for weights)
    for p in model.parameters():
        p.requires_grad_(False)
    model.train()  # IMPORTANT: cuDNN RNN backward requires training mode

    # Feature dimension is nTX*nRX*nSubC: 90 for TAR/JAR (1x3x30) but 104 for
    # RUAR (2x2x26), so infer it from the data rather than hardcoding 90.
    if nFeat is None:
        for _x, _y in dataloader:
            nFeat = _x.shape[-1]
            break

    # universal multiplicative perturbation over time×features
    delta_m = torch.ones((1, longestlen, nFeat), device=device)

    @torch.no_grad()
    def uasr():
        total, wrong = 0, 0
        for x, y in dataloader:
            model.eval()
            x, y = x.to(device), y.to(device)
            x = torch.from_numpy(signal.resample_poly(\
                x.cpu(), 1, dSampRatio, axis=1)).to(device)
            xFlatten = x.view(x.shape[0], -1)
            x = (torch.div(xFlatten,\
                LA.norm(xFlatten, dim=1).unsqueeze(1)) *\
                x.shape[1]).view(x.shape)

            x = resample_to_len_1T90(x, longestlen)      # (1, L, 90)
            x_adv = x * delta_m                          # multiplicative UAP
            pred = model(x_adv).argmax(dim=1)            # model must map (1,L,90)->logits
            wrong += (pred != y).sum().item()
            total += 1
        return wrong / max(total, 1)

    def untargeted_cw_loss(logits, y_true):
        # logits: (1, C), y_true: (1,)
        Cc = logits.shape[1]
        true_logit = logits.gather(1, y_true.view(-1,1)).squeeze(1)
        max_others = torch.max(
            logits.masked_fill(F.one_hot(y_true, Cc).bool(), -inf), dim=1
        ).values
        # L_u(x') = max(Z_y - max_{i≠y} Z_i, -xi)
        return torch.maximum(true_logit - max_others, torch.tensor(-xi, device=logits.device)).mean()

    hist = {"UASR": []}

    for _ in range(max_outer_loops):
        cur = uasr()
        hist["UASR"].append(cur)
        if cur >= tau_ASR:
            break

        for x, y in dataloader:
            x, y = x.to(device), y.to(device)
            x = resample_to_len_1T90(x, longestlen)    # (1, L, 90)

            x_mul = x * delta_m                        # (1, L, 90)

            # standard UAP: only extend the perturbation for samples it doesn't
            # fool yet
            with torch.no_grad():
                model.eval()
                if model(x_mul).argmax(dim=1).item() != y.item():
                    continue

            # tanh box for the change of variables (Eq. 12). A fixed (0, 1) box puts
            # most normalized CSI (signed, mostly > 1) on the clamp where tanh is
            # saturated, so no gradient reaches w and the result ignores the model:
            # by default span the sample's own range with a margin instead.
            if sigma is None:
                xMin, xMax = x_mul.min().item(), x_mul.max().item()
                boxLo = xMin - 0.5 * (xMax - xMin)
                boxHi = xMax + 0.5 * (xMax - xMin)
            else:
                boxLo, boxHi = 0.0, sigma
            def toBox(w):
                return boxLo + (boxHi - boxLo) * 0.5 * (torch.tanh(w) + 1.0)

            # inverse-tanh init for w (Eq. 12)
            eps = 1e-6
            z = torch.clamp(2.0 * (x_mul - boxLo) / (boxHi - boxLo) - 1.0, -1 + eps, 1 - eps)
            w = torch.atanh(z).detach().clone().requires_grad_(True)

            c_lo, c_hi, c = c_lower, c_upper, c_lower

            for _ in range(inner_epochs):
                x_prime = toBox(w)                      # (1, L, 90)
                delta = x_prime - x_mul

                model.train()

                logits = model(x_prime)                 # -> (1, C)
                Lu = untargeted_cw_loss(logits, y)
                L_total = delta.flatten(1).norm(p=2, dim=1).mean() + c * Lu

                w.grad = None
                L_total.backward()
                with torch.no_grad():
                    w -= eta * w.grad

                with torch.no_grad():
                    x_tmp = toBox(w)
                    model.train()
                    Lu_now = untargeted_cw_loss(model(x_tmp), y)

                if Lu_now.item() > 0:
                    c_lo = c
                else:
                    c_hi = c
                c = 0.5 * (c_hi + c_lo)

            with torch.no_grad():
                x_prime = toBox(w)
                delta = x_prime - x_mul

                # PSR clamp: PSR = ||δ||_2 / ||x||_2
                psr = (delta.flatten(1).norm(p=2, dim=1).mean()
                       / (x_mul.flatten(1).norm(p=2, dim=1).mean() + 1e-12))
                if psr.item() > tau_PSR:
                    delta *= (tau_PSR / psr)

                # compose with the current universal perturbation:
                # δ_m ← δ_m · (x·δ_m + δ)/(x·δ_m) ; clamp
                # (replacing δ_m with (x·δ_m + δ)/(x·δ_m) dropped what earlier
                # samples contributed, leaving only the last sample's update)
                delta_m = delta_m * (x_mul + delta) / (x_mul + 1e-12)
                delta_m = delta_m.clamp(delta_m_min, delta_m_max)

    return delta_m.detach(), hist

import torch

def compute_stft_feature(
    batch: torch.Tensor,
    nTX=2,
    nRX=2,
    nSubC=26,
    win_len: int = 10,
    overlap: int = 5,
    center: bool = False,
    device: str = "cpu"
):
    """
    Convert batched CSI input -> STFT features.

    Parameters
    ----------
    batch : torch.Tensor
        Shape (B, T, nTX*nRX*nSubC), e.g. (B, 250, 104).
    nTX, nRX, nSubC : int
        Dimensions for reshaping flattened input.
    win_len : int
        STFT window length (default 10).
    overlap : int
        STFT overlap length (default 5).
    center : bool
        torch.stft center flag (default False).
    device : str
        Torch device.

    Returns
    -------
    out : torch.Tensor
        Shape (B, nTX*nRX, nFreq, nFrames, nSubC).
        For example: (B, 4, 6, 49, 26).
    """
    B, T, flat_dim = batch.shape
    assert flat_dim == nTX * nRX * nSubC, "flattened dim mismatch"

    hop = win_len - overlap
    window = torch.hann_window(win_len, periodic=True, device=device)
    n_freq = win_len // 2 + 1
    n_frames = (T - win_len) // hop + 1

    # Reshape to (B, T, nTX, nRX, nSubC)
    batch = batch.view(B, T, nTX, nRX, nSubC).to(device)

    out = torch.empty(B, nTX * nRX, n_freq, n_frames, nSubC, dtype=torch.float32, device=device)

    for b in range(B):
        pair_idx = 0
        for tx in range(nTX):
            for rx in range(nRX):
                spec_list = []
                for sc in range(nSubC):
                    x = batch[b, :, tx, rx, sc]  # (T,)
                    X = torch.stft(
                        x,
                        n_fft=win_len,
                        hop_length=hop,
                        win_length=win_len,
                        window=window,
                        center=center,
                        return_complex=True
                    )
                    spec_list.append(X.abs().unsqueeze(-1))  # (nFreq, nFrames, 1)
                out[b, pair_idx] = torch.cat(spec_list, dim=-1)  # (nFreq, nFrames, nSubC)
                pair_idx += 1

    return out