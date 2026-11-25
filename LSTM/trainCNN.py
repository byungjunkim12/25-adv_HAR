import argparse
import random
import json
import sys
import os

import numpy as np
import torch
from torch.utils.data import DataLoader

from collections import defaultdict

sys.path.append('./../')
from utils.utilities import *
from utils.utilitiesDL import *
from utils.utilities_CNN import *

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('-i', "--inputJson", type=str, help='input JSON filename')
    parser.add_argument('-c', "--cuda", type=int, default=0, help='cuda device number')
    
    args = parser.parse_args()
    inputJsonFileName = args.inputJson
    cudaDeviceNumber = args.cuda

    if cudaDeviceNumber >= 0:
        device = torch.device("cuda:" + str(cudaDeviceNumber))
    else:
        device = torch.device("cpu")
    
    inputJsonFile = open("./inputJson/LSTM/" + inputJsonFileName + ".json", "r")
    inputJson = json.load(inputJsonFile)
    dataPathBase = inputJson["dataPathBase"]
    dataType = inputJson["dataType"]
    dSamp = inputJson["dSamp"]
    padLen = inputJson["padLen"]
    biDir = inputJson["biDir"]
    nHidden = inputJson["nHidden"]
    batchSize = inputJson["batchSize"]
    LR = inputJson["learningRate"]
    surro = inputJson["surro"]
    targetType = inputJson["targetType"]
    fromInit = inputJson["fromInit"]
    # ViT-only knobs; defaults preserve the previous hardcoded values.
    nLayersViT = inputJson.get("nLayersViT", 4)
    embedDimViT = inputJson.get("embedDimViT", 128)

    inputJsonFile.close()
        
    if dataType == 'RUAR':
        fs = 100
        nSubC = 26
        nTX = 2
        nRX = 2
        padLen = 0
        
        activities = ['run', 'sitstand', 'still', 'turn', 'walk']
        modelWin = False
        
        if targetType == 'vit':
                # Each stored sample already has fixed length 250.
                seqLen = 250

    print('TrainLSTM, json:', inputJsonFileName, 'device:', device)
    # load windowed data from csv file
    dataPath = dataPathBase + "HAR_" + dataType + "/"
    if dataType == 'RUAR':
        dataPath = dataPath + "dS_" + str(dSamp) + "/" 
        # dataPath = dataPath + "dSamp_" + str(dSamp) + "_complex_env/"

    dataDict = {file:[] for file in activities}
    for actIdx, activity in enumerate(activities):
        longestLen = 0
        shortestLen = 10000
        dataDict[activity] = defaultdict(list)

        xxLoadNP = np.load(dataPath + "xx_" + activity + ".npy", allow_pickle=True)
        # print('shape', xxLoadNP.shape)
        for dataInd, data in enumerate(xxLoadNP):
            dataSlide = []
            if data.shape[0] > longestLen:
                longestLen = data.shape[0]
            if data.shape[0] < shortestLen:
                shortestLen = data.shape[0]
            # print(data.shape)
            if modelWin:
                dataWin = True
                for i in range(padLen, data.shape[0]-seqLen, slideLen):
                    dataSlide.append(data[i:i+seqLen])
                dataDict[activity]['input'] = dataDict[activity]['input'] + dataSlide
            else:
                dataWin = False
                # print(data.shape)
                dataDict[activity]['input'].append(data)
            dataDict[activity]['label'] = actIdx*\
                torch.ones(len(dataDict[activity]['input']), dtype=int, device=device)
        print(activity+":", len(dataDict[activity]['input']), \
            'longest:', longestLen, 'shortest:', shortestLen)
    if modelWin:
        padLen = 0
    elif targetType != 'vit':
        seqLen = 0
        
    # split data into train and test
    trData = list()
    tsData = list()
    random.seed(1)
    print('# of tr, ts, and total data: ')
    for actIndex, activity in enumerate(activities):
        dataset = CSIDataset(dataDict[activity],\
                            device,\
                            normalize=True,\
                            nSubC=nSubC,\
                            nTX=nTX,\
                            nRX=nRX,\
                            padLen=padLen)
        nTrData = np.floor(len(dataset)*0.5).astype(int)
        nTsData = np.floor(len(dataset)).astype(int) - nTrData

        if dataType == "RUAR":
            if modelWin:
                trDataList = random.sample(range(len(dataset)), int(0.5*len(dataset)))
                tsDataList = list(set(range(len(dataset))) - set(trDataList))
            else:
                filteredList = []
                if actIndex == 0:
                    filteredList = [1, 11, 14, 22, 27, 29, 39, 43, 46, 49, 52, 60]
                elif actIndex == 1:
                    filteredList = [3, 15, 22, 24, 27, 29, 32, 43, 55, 59, 67, 68]
                elif actIndex == 2:
                    filteredList = [0, 1, 4, 10, 15, 24, 29, 43, 59, 61, 67, 68]
                elif actIndex == 3:
                    filteredList = [3, 10, 21, 22, 39, 43, 46, 53, 60, 62, 63, 68]
                elif actIndex == 4:
                    filteredList = [10, 14, 22, 27, 29, 32, 39, 40, 42, 43, 68, 71]

                # Target is trained on the full set: the attack evaluation
                # targets the best-fit classifier, not a held-out-generalization
                # one. NOTE: tsDataList is therefore a subset of trDataList for
                # the target, so tsAcc below is a fit measure, not a
                # generalization measure.
                surroTrList = [2, 5, 6, 9, 12, 16, 18, 19, 20, 25, 26, 31, 34, 35, 36, 37, 38,\
                            44, 47, 48, 50, 51, 56, 57, 58, 64, 65, 66, 69, 70]

                if surro:
                    trDataList = list(set(range(len(dataset))).intersection(set(surroTrList)))
                    tsDataList = list(set(range(len(dataset))) - set(filteredList))
                else:
                    trDataList = list(set(range(len(dataset))))
                    tsDataList = list(set(range(len(dataset))) - set(filteredList))


        trData.append(torch.utils.data.Subset(dataset, trDataList))
        tsData.append(torch.utils.data.Subset(dataset, tsDataList))
        print(activity, len(trDataList), len(tsDataList), len(dataset))

    trDataset = torch.utils.data.ConcatDataset(trData) # concatenating dataset lists
    tsDataset = torch.utils.data.ConcatDataset(tsData)

    if modelWin:
        trLoader = DataLoader(trDataset,\
                            batch_size=batchSize,\
                            shuffle=True,\
                            generator=torch.Generator())
        tsLoader = DataLoader(tsDataset,\
                            batch_size=batchSize,\
                            shuffle=True,\
                            generator=torch.Generator())
    else:
        trLoader = DataLoader(trDataset, batch_size=batchSize, shuffle=True, collate_fn=collate_fn)
        tsLoader = DataLoader(tsDataset, batch_size=batchSize, shuffle=True, collate_fn=collate_fn)
    print("# of tr data:", len(trDataset), "# of ts data:", len(tsDataset))

    LSTMLoss = torch.nn.CrossEntropyLoss()
    maxPatience = 200
    nEpoch = 1000

    if surro:
        modelName = dataType + '_surro_' + targetType + "_dS_" + str(dSamp)
    else:
        modelName = dataType + "_target_" + targetType + "_dS_" + str(dSamp)

    # if dataWin:
    #     modelName = modelName + '_win_Bi'
    HARNetSavePath = './model/LSTM/' + modelName + ".cpkt"
    print("targetType: ", targetType)
    if targetType == 'ImgFi':
        seqLen = 512
        HARNet = ImgFiCNN(num_classes=len(activities),\
                        device=device,\
                        in_pairs=nTX*nRX,\
                        n_subc=nSubC)
    elif targetType == 'vit':
        seqLen = 250
        # Geometry of compute_stft_feature() output, derived from its
        # win_len/overlap defaults so this stays in sync if they change.
        stftWinLen = 10
        stftOverlap = 5
        nFreq = stftWinLen // 2 + 1
        nFrames = (seqLen - stftWinLen) // (stftWinLen - stftOverlap) + 1
        HARNet = ViTNet_CSI(
            nClasses=len(activities),
            device=device,
            input_mode='stft',
            seq_length=seqLen,
            num_rx=nRX,
            num_tx=nTX,
            num_subcarriers=nSubC,
            num_freq=nFreq,
            num_frames=nFrames,
            patch_size=(nFreq, 7),
            embed_dim=embedDimViT,
            num_heads=4,
            num_layers=nLayersViT,
            mlp_dim=512,
            dropout=0.1,
        )
        print('ViT layers:', nLayersViT, 'embed dim:', embedDimViT)

    HARNet.to(device)
    if fromInit:
        if targetType != 'vit':
            HARNet.apply(init_weights)
    else:
        HARNet.load_state_dict(torch.load(HARNetSavePath, map_location=device, weights_only=True))
    if targetType == 'vit':
        opt = torch.optim.AdamW(HARNet.parameters(), lr=LR, weight_decay=1e-4)
    else:
        opt = torch.optim.Adam(HARNet.parameters(), lr=LR)

    bestAcc = 0.0
    patience = 0
    fastConvg = True
    torch.set_num_threads(1)
    print('save model path:', HARNetSavePath)
    for epoch in range(nEpoch):
        runningLoss = 0.0
        HARNet.train()
        for trData in trLoader:
            if modelWin:
                trInput = trData['input']
                trLabel = trData['label'].to(device)
            else:
                trInput, trLabel = trData
                trInput = trInput[:, padLen:, :]
            trInputFeat = compute_stft_feature(trInput, device=device)
            opt.zero_grad()
            trOutput = HARNet(trInputFeat)
            trLabel = trLabel.to(device)
            trloss = LSTMLoss(trOutput, trLabel)
            trloss.backward()
            opt.step()
            runningLoss += trloss.item()
            
        avgTrLoss = runningLoss / len(trLoader)
        accTrain = getAcc_CNN(trLoader,\
                        HARNet,\
                        HARNet,\
                        dSamp,\
                        dSamp,\
                        modelWin=modelWin,\
                        seqLen=seqLen,\
                        dataWin=dataWin,\
                        inputLen=0)
        
        runningLoss = 0.0
        HARNet.eval()
        for tsData in tsLoader:
            if modelWin:
                tsInput = tsData['input']
                tsLabel = tsData['label']
            else:
                tsInput, tsLabel = tsData
                tsInput = tsInput[:, padLen:, :]
            tsInputFeat = compute_stft_feature(tsInput, device=device)
            opt.zero_grad()
            tsOutput = HARNet(tsInputFeat)
            tsLabel = tsLabel.to(device)
            tsloss = LSTMLoss(tsOutput, tsLabel)
            runningLoss += tsloss.item()

        avgTsLoss = runningLoss / len(tsLoader)
        accTest = getAcc_CNN(tsLoader,\
                        HARNet,\
                        HARNet,\
                        dSamp,\
                        dSamp,\
                        modelWin=modelWin,\
                        seqLen=seqLen,\
                        dataWin=dataWin)

        print('Epoch: %d, trLoss: %.3f, trAcc: %.3f, tsLoss: %.3f, tsAcc: %.3f'\
            % (epoch, avgTrLoss, accTrain, avgTsLoss, accTest), end=' ')
        if bestAcc < accTest:
            bestAcc = accTest
            print('saving model', end=' ')
            torch.save(HARNet.state_dict(), HARNetSavePath)  # saving model with best test accuracy
            patience = 0
        print(' ')

        # early stopping if model converges twice
        patience += 1
        if patience > maxPatience:
            if fastConvg:
                LR = LR/5
                opt = torch.optim.Adam(HARNet.parameters(), lr=LR, weight_decay=5e-4)
                HARNet.load_state_dict(torch.load(HARNetSavePath, weights_only=True))
                patience = 0
                fastConvg = False
                print('fast convergence ends')
            else:
                break

    print('Training finished')


if __name__ == "__main__":
    main()