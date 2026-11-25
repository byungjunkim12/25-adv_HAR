import torch
import random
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
from utils.utilities import *


def getAcc_CNN(loader,\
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
        surroLoader=None):
    
    # get accuracy from predictions
    pred_l,label_l = getPreds_CNN(loader,\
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
                            nTX=1,\
                            surroLoader=surroLoader)

    correct = 0.
    for pred, label in zip(pred_l,label_l):
        # print(pred_l, label_l)
        correct += (pred==label)

    return correct/len(pred_l)


def getPreds_CNN(loader,\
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
            surroLoader=None):
    
    # get predictions from network
    dSampRatio = int(dSampSurro/dSampTarget)
    device = modelTarget.device
    modelTarget.eval()
    pred_l  = []
    label_l = []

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
            # longestLenList[-1] is the LAST class's entry, which is still 0 for
            # every class but the last -> zeros(1, 0, F) and a shape error on the
            # first accumulate. Must index the current class.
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
    
    elif attType == 'cw':
        longestLen_all = 0
        for batch in surroLoader:
            batchInput, batchLabel = batch
            batchInput = torch.from_numpy(signal.resample_poly(\
                batchInput.cpu(), 1, dSampRatio, axis=1)).to(device)
            batchInputFlatten = batchInput.view(batchInput.shape[0], -1)
            batchInput = (torch.div(batchInputFlatten,\
                LA.norm(batchInputFlatten, dim=1).unsqueeze(1)) *\
                batchInput.shape[1]).view(batchInput.shape)

            longestLen_all = max(longestLen_all, batchInput.size(1))

        delta_m, _ = untargeted_multiplicative_uap_1T90(
            modelSurro, surroLoader, device="cuda", longestlen = longestLen_all,
            eta=1e-2, tau_ASR=0.9, tau_PSR=attAmpRatio,
            sigma=1.0, c_lower=1e-3, c_upper=1, 
            max_outer_loops=10, inner_epochs=5, dSampRatio=dSampRatio
        )
        attSig_long = torch.ones_like(delta_m) - delta_m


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
            attSig = getFGM(batchInput, batchLabel, modelTarget)
        elif attType == 'blackFGM':
            attSig = getFGM(batchInput, batchLabel, modelSurro)
        elif attType == 'WiCAM':
            attSig = getFGM(batchInput, batchLabel, modelSurro)
            max_abs = attSig.abs().amax(dim=(1, 2), keepdim=True)
            threshold = 0.4 * max_abs
            attSig = torch.where(attSig.abs() < threshold, torch.zeros_like(attSig), attSig)
            # print('attSig', attSig.shape, torch.max(torch.abs(attSig.view(batchInput.shape[0], -1)), dim=1))
            
        elif attType == 'univFGM':
            attSig = torch.from_numpy(\
                signal.resample_poly(\
                avgAttSigList[batchLabel.item()].cpu(),\
                batchInput.size(1),\
                longestLenList[batchLabel.item()],\
                axis=1)).to(device)
            # print(attSig.shape, batchInput.shape)
            # should be checked if it can handle batchSize > 1

        elif attType == 'cw':
            attSig = torch.from_numpy(\
                signal.resample_poly(\
                attSig_long.cpu(),\
                batchInput.size(1),\
                longestLen_all,\
                axis=1)).to(device)

        elif attType == 'BC':
            # print(batchInput.shape, end=' ')
            batchInputBC = torch.stack([batchInput[0, i:i+inputLen, :]\
                        for i in range(batchInput.shape[1]-inputLen)], dim=0)
            attSig = modelSurro(batchInputBC).unsqueeze(0)
            # batchInput = batchInput[:, inputLen:, :]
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
            # batchInput = batchInput[:, inputLen:, :]
            batchInputFlatten = batchInput.view(batchInput.shape[0], -1)
            batchInput = (torch.div(batchInputFlatten,\
                        LA.norm(batchInputFlatten, dim=1).unsqueeze(1)) *\
                        torch.numel(batchInput) / batchInput.shape[-1])\
                        .view(batchInput.shape)
        
        if remoteAtt:
            # print(batchInput.shape, attSig.shape)
            # GAIL/BC still hold the full sequence here, so drop the observation
            # window. The gradient attacks were already truncated at the top of
            # the loop -- slicing again would double-truncate.
            if attType == 'GAIL' or attType == 'BC':
                attSig = getAdvMIMO(batchInput[:, inputLen:, :], attSig, device, nTX)
            else:
                attSig = getAdvMIMO(batchInput, attSig, device, nTX)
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
                    LTF = torch.ones(batchInput[:, inputLen:, :].shape, device=device)
                    attSigNorm = getRealAdv(attSig, attAmpRatio, device).unsqueeze(0)
                    attSigNorm = attAmpRatio *\
                        LA.norm(LTF.view(batchInput[:, inputLen:, :].shape[0], -1)) *\
                        torch.div(attSig, LA.norm(attSig.view(batchInput[:, inputLen:, :].shape[0], -1)))
                else:
                    attSigNorm = attAmpRatio *\
                        LA.norm(LTF.view(batchInput.shape[0], -1)) *\
                        torch.div(attSig, LA.norm(attSig.view(batchInput.shape[0], -1)))
                # print(batchInput.shape, attSig.shape, attSigNorm.shape)
            # print(batchInput.shape, LTF.shape, attSigNorm.shape)
            # print(LA.norm(LTF.view(batchInput.shape[0], -1), dim=1)[:5])
            # print(LA.norm(attSigNorm.view(batchInput.shape[0], -1), dim=1)[:5])
            # Must be out-of-place: getFGM() sets requires_grad on batchInput,
            # and writing in-place into a view of a leaf variable that requires
            # grad is an autograd error. GAIL/BC leave the first inputLen
            # observation samples unperturbed; the gradient attacks were already
            # truncated at the top of the loop, so they scale the whole tensor
            # (matching utilities.py:423).
            if attType == 'GAIL' or attType == 'BC':
                batchInput = torch.cat(
                    [batchInput[:, :inputLen, :],
                     torch.mul(batchInput[:, inputLen:, :], (LTF+attSigNorm))], dim=1)
            else:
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
        batchInputFeat = compute_stft_feature(batchInput, device=device)
        # print(batchInputFeat.shape)
        outputs = modelTarget(batchInputFeat)
        pred_l.extend(outputs.detach().max(dim=1).indices.cpu().tolist())
        label_l.extend(batchLabel.cpu().tolist())

    return pred_l, label_l



class CSIStftAug:
    def __init__(self, p_time_mask=0.5, p_freq_mask=0.3, p_sc_mask=0.4, p_pair_drop=0.2,
                 time_w=5, freq_w=1, sc_w=3, noise_sigma=0.02, p_shift=0.3, max_shift=3):
        self.p_time_mask = p_time_mask
        self.p_freq_mask = p_freq_mask
        self.p_sc_mask   = p_sc_mask
        self.p_pair_drop = p_pair_drop
        self.time_w = time_w
        self.freq_w = freq_w
        self.sc_w   = sc_w
        self.noise_sigma = noise_sigma
        self.p_shift = p_shift
        self.max_shift = max_shift

    def __call__(self, x):
        # x: (B, 4, 6, 49, 26)
        B, P, Fq, T, SC = x.shape
        x = x.clone()

        # Gaussian jitter
        if self.noise_sigma > 0:
            x += self.noise_sigma * x.std() * torch.randn_like(x)

        for b in range(B):
            # time shift
            if random.random() < self.p_shift:
                s = random.randint(-self.max_shift, self.max_shift)
                x[b] = torch.roll(x[b], shifts=s, dims=2)  # roll along frames axis? careful: dims: (P,Fq,T,SC)
                # correct: frames is dim=2 if x[b] is (P,Fq,T,SC) -> actually it's dim=2 indeed.

            # time mask
            if random.random() < self.p_time_mask:
                w = random.randint(1, self.time_w)
                t0 = random.randint(0, max(0, T - w))
                x[b, :, :, t0:t0+w, :] = 0

            # freq mask
            if random.random() < self.p_freq_mask and Fq > 1:
                w = min(self.freq_w, Fq)
                f0 = random.randint(0, max(0, Fq - w))
                x[b, :, f0:f0+w, :, :] = 0

            # subcarrier mask
            if random.random() < self.p_sc_mask:
                w = random.randint(1, self.sc_w)
                s0 = random.randint(0, max(0, SC - w))
                x[b, :, :, :, s0:s0+w] = 0

            # pair dropout
            if random.random() < self.p_pair_drop:
                p = random.randint(0, P-1)
                x[b, p, :, :, :] = 0

        return x