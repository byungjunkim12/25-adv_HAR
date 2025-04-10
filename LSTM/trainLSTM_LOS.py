import argparse
import random
import json
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

from collections import defaultdict

# sys.path.append('./../')
from utils.utilities import *
from utils.utilitiesDL import *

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
    
    inputJsonFile.close()

    if dataType == 'JAR':
        fs = 320
        nSubC = 30
        nRX = 3
        padLen = 0
        
        activities = ['still', 'fall', 'walk', 'turn', 'sitstand', 'pickup']
        if targetType == 'STC' or targetType == 'STCnew':
            modelWin = True
            seqLen = 512
            slideLen = 128
            minData = 4350
        else:
            modelWin = False
        
    elif dataType == "TAR":
        fs = 1000
        nSubC = 30
        nRX = 3
        activities = ['bed', 'fall', 'run', 'sitdown', 'standup', 'walk']
        if targetType == 'survey':
            modelWin = True
            seqLen = 500
            slideLen = 100
            minData = 328
        elif targetType == 'att':
            modelWin = True
            seqLen = 1000
            slideLen = 200
            minData = 328
        else:
            modelWin = False


    print('TrainLSTM, json:', inputJsonFileName, 'device:', device)
    # load windowed data from csv file
    dataPath = dataPathBase + "HAR_" + dataType + "/"
    if dataType == "TAR":
        dataPath = dataPath + "dS_" + str(dSamp) + "_pad_" + str(padLen) + "/"
    elif dataType == 'JAR':
        if surro:
            trDataPath = dataPath + "dS_" + str(dSamp) + "_LOS/"
            tsDataPath = dataPath + "dS_" + str(dSamp) + "_NLOS/"
        else:
            trDataPath = dataPath + "dS_" + str(dSamp) + "_NLOS/"
            tsDataPath = dataPath + "dS_" + str(dSamp) + "_LOS/"
        # dataPath = dataPath + "dSamp_" + str(dSamp) + "_complex_env/"

            
    trDataDict = {file:[] for file in activities}
    tsDataDict = {file:[] for file in activities}
    for actIdx, activity in enumerate(activities):
        longestLen = 0
        trDataDict[activity] = defaultdict(list)
        tsDataDict[activity] = defaultdict(list)

        trxxLoadNP = np.load(trDataPath + "xx_" + activity + ".npy", allow_pickle=True)
        for dataInd, data in enumerate(trxxLoadNP):
            if data.shape[0] > longestLen:
                longestLen = data.shape[0]
            # print(data.shape)
            dataWin = False
            trDataDict[activity]['input'].append(data)
            trDataDict[activity]['label'] = actIdx*\
                torch.ones(len(trDataDict[activity]['input']), dtype=int, device=device)

        tsxxLoadNP = np.load(tsDataPath + "xx_" + activity + ".npy", allow_pickle=True)        
        for dataInd, data in enumerate(tsxxLoadNP):
            if data.shape[0] > longestLen:
                longestLen = data.shape[0]
            # print(data.shape)
            tsDataDict[activity]['input'].append(data)
            tsDataDict[activity]['label'] = actIdx*\
                torch.ones(len(tsDataDict[activity]['input']), dtype=int, device=device)
            
        print(activity+":", len(trDataDict[activity]['input']), len(tsDataDict[activity]['input']))
    if modelWin:
        padLen = 0
    else:
        seqLen = 0
        
    # split data into train and test
    trData = list()
    tsData = list()
    random.seed(1)
    print('# of tr, ts, and total data: ')
    for actIndex, activity in enumerate(activities):
        trDataset = CSIDataset(trDataDict[activity],\
                            device,\
                            normalize=True,\
                            nSubC=nSubC,\
                            nRX=nRX,\
                            padLen=padLen)
        tsDataset = CSIDataset(tsDataDict[activity],\
                            device,\
                            normalize=True,\
                            nSubC=nSubC,\
                            nRX=nRX,\
                            padLen=padLen)

        if dataType == "JAR":
            padLen = 0
            if modelWin:
                trDataList = random.sample(range(minData), int(0.5*minData))
                tsDataList = list(set(range(minData)) - set(trDataList))
                
                # trDataList = random.sample(range(len(dataset)), int(0.5*len(dataset))
                # tsDataList = list(set(range(len(dataset))) - set(trDataList))
            else:
                # trDataList = list(range(min(len(trDataset), 1200)))
                # tsDataList = list(range(min(len(tsDataset), 1200)))

                trDataList = list(range(min(len(trDataset), 400)))
                tsDataList = list(range(min(len(tsDataset), 400)))

        trData.append(torch.utils.data.Subset(trDataset, trDataList))
        tsData.append(torch.utils.data.Subset(tsDataset, tsDataList))
        print(activity, len(trDataList), len(tsDataList))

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
    maxPatience = 100
    nEpoch = 1000

    if surro:
        modelName = dataType + '_surro_' + targetType + "_dS_" + str(dSamp) + "_LOS"
    else:
        modelName = dataType + "_target_" + targetType + "_dS_" + str(dSamp) + "_LOS"
    HARNetSavePath = './model/LSTM/' + modelName + ".cpkt"

    if modelWin:
        if targetType == 'survey':
            HARNet = LSTMNet(nClasses=len(activities),\
                input_size=nSubC*nRX,\
                bidirectional=biDir,\
                hidden_size=nHidden,\
                num_layers=1,\
                seq_length=seqLen,\
                device=device)
        elif targetType == 'att':
            HARNet = LSTMNet_att(nClasses=len(activities),\
                            input_size=nSubC*nRX,\
                            bidirectional=biDir,\
                            hidden_size=nHidden,\
                            num_layers=1,\
                            seq_length=seqLen,\
                            device=device)
        elif targetType == 'STC':
            seqLen = 512
            HARNet = LSTMNet_STC(nClasses=len(activities),\
                            input_size=1,\
                            bidirectional=biDir,\
                            hidden_size=nHidden,\
                            num_layers=1,\
                            seq_length=seqLen,\
                            device=device)
        elif targetType == 'STCnew':
            seqLen = 512
            HARNet = LSTMNet_STCnew(nClasses=len(activities),\
                            input_size=1,\
                            bidirectional=biDir,\
                            hidden_size=nHidden,\
                            num_layers=1,\
                            seq_length=seqLen,\
                            device=device)
    else:
        HARNet = VarLSTMNet(nClasses=len(activities),\
                        input_size=nSubC*nRX,\
                        bidirectional=biDir,\
                        hidden_size=nHidden,\
                        num_layers=1,\
                        device=device)
    HARNet.to(device)
    if fromInit:
        HARNet.apply(init_weights)
    else:
        HARNet.load_state_dict(torch.load(HARNetSavePath, map_location=device, weights_only=True))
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
            opt.zero_grad()
            trOutput = HARNet(trInput)
            trLabel = trLabel.to(device)
            trloss = LSTMLoss(trOutput, trLabel)
            trloss.backward()
            opt.step()
            runningLoss += trloss.item()
            
        avgTrLoss = runningLoss / len(trLoader)
        accTrain = getAcc(trLoader,\
                        HARNet,\
                        HARNet,\
                        dSamp,\
                        dSamp,\
                        modelWin=modelWin,\
                        seqLen=seqLen,\
                        dataWin=dataWin,\
                        inputLen=0)

        runningLoss = 0.0
        for tsData in tsLoader:
            if modelWin:
                tsInput = tsData['input']
                tsLabel = tsData['label']
            else:
                tsInput, tsLabel = tsData
                tsInput = tsInput[:, padLen:, :]
            opt.zero_grad()        
            tsOutput = HARNet(tsInput)
            tsLabel = tsLabel.to(device)
            tsloss = LSTMLoss(tsOutput, tsLabel)
            runningLoss += tsloss.item()

        avgTsLoss = runningLoss / len(tsLoader)
        accTest = getAcc(tsLoader,\
                        HARNet,\
                        HARNet,\
                        dSamp,\
                        dSamp,\
                        modelWin=modelWin,\
                        seqLen=seqLen,\
                        dataWin=dataWin)

        print('Epoch: %d, trLoss: %.3f, trAcc: %.3f, tsLoss: %.3f, tsAcc: %.3f'\
            % (epoch, avgTrLoss, accTrain, avgTsLoss, accTest), end=' ')
        if bestAcc < accTrain:
            bestAcc = accTrain
            print('saving model', end=' ')
            torch.save(HARNet.state_dict(), HARNetSavePath)  # saving model with best test accuracy
            patience = 0
        print(' ')

        # early stopping if model converges twice
        patience += 1
        if patience > maxPatience:
            if fastConvg:
                LR = LR/5
                opt = torch.optim.Adam(HARNet.parameters(), lr=LR)
                HARNet.load_state_dict(torch.load(HARNetSavePath, weights_only=True))
                patience = 0
                fastConvg = False
                print('fast convergence ends')
            else:
                break

    print('Training finished')


if __name__ == "__main__":
    main()