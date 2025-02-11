import argparse
import random
import json
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

from collections import defaultdict

sys.path.append('./../')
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

    inputJsonFile = open("./../inputJson/BC/" + inputJsonFileName + ".json", "r")
    inputJson = json.load(inputJsonFile)
    dataPathBase = inputJson["dataPathBase"]
    dataType = inputJson["dataType"]
    surroModelName = inputJson["surroModelName"]
    dSamp = inputJson["dSamp"]
    padLen = inputJson["padLen"]
    biDir = inputJson["biDir"]
    nHidden = inputJson["nHidden"]
    batchSize = inputJson["batchSize"]
    LR = inputJson["learningRate"]
    inputLen = inputJson["inputLen"]
    surro = inputJson["surro"]
    fromInit = inputJson["fromInit"]
    # dataWin = inputJson["dataWin"]
    # modelWin = inputJson["modelWin"]
    # targetType = inputJson["targetType"]

    inputJsonFile.close()
    
    if dataType == 'JAR':
        fs = 320
        nSubC = 30
        nRX = 3
        
        activities = ['still', 'fall', 'walk', 'turn', 'sitstand', 'pickup']
        
    elif dataType == "TAR":
        fs = 1000 // dSamp
        nSubC = 30
        nRX = 3
        activities = ['bed', 'fall', 'run', 'sitdown', 'standup', 'walk']
    
    print('Train BC, json:', inputJsonFileName, 'device:', device)
    # load windowed data from csv file
    dataPath = dataPathBase + "HAR_" + dataType + "/"
    if dataType == 'TAR':
        dataPath = dataPath + "dS_" + str(dSamp) + "_pad_" + str(padLen) + "/"

    print("Data:", dataType + ", Dataset path:", dataPath)
    HARNetSurroPath = './../model/selected/' + surroModelName + '.cpkt'
    print("Surrogate model path: ", HARNetSurroPath)        
    HARNetSurro = VariableLSTMNet(nClasses=len(activities),\
                    input_size=nSubC*nRX,\
                    bidirectional=biDir,\
                    hidden_size=nHidden,\
                    num_layers=1,\
                    device=device)
    HARNetSurro.load_state_dict(torch.load(HARNetSurroPath, map_location=device, weights_only=True))
    HARNetSurro = HARNetSurro.to(device)
    HARNetSurro.train()

    attAmpRatio = 0.1
    dataDict = {file:[] for file in activities}
    for actIdx, activity in enumerate(activities):
        longestLen = 0
        shortestLen = 10000
        dataDict[activity] = defaultdict(list)

        xxLoadNP = np.load(dataPath + "xx_" + activity + ".npy", allow_pickle=True)
        for dataInd, data in enumerate(xxLoadNP):
            if data.shape[0] > longestLen:
                longestLen = data.shape[0]
            if data.shape[0] < shortestLen:
                shortestLen = data.shape[0]
            # print(data.shape)
            dataDict[activity]['input'].append(data)

            FGM = torch.squeeze(getFGM(torch.from_numpy(data[padLen:, :])\
                            .float().unsqueeze(0).to(device),\
                        torch.tensor(actIdx).unsqueeze(0).to(device),\
                        HARNetSurro))
            FGM = attAmpRatio * FGM *\
                LA.norm(torch.from_numpy(data[padLen:, :])) / LA.norm(FGM)
            dataDict[activity]['FGM'].append(FGM.cpu().numpy())
            dataDict[activity]['label'] =\
                actIdx*torch.ones((xxLoadNP.shape[0]), dtype=int, device=device)
        print(activity, len(dataDict[activity]['input']),\
            len(dataDict[activity]['label']), shortestLen, longestLen)
        # print(activity+":", dataDict[activity]['input'].shape)

    batchSize = 1
    trData = list()
    tsData = list()

    random.seed(1)
    for actIndex, activity in enumerate(activities):
        dataset = CSIDataset(dataDict[activity],\
                            device,\
                            normalize=True,\
                            nSubC=nSubC,\
                            nRX=nRX,\
                            padLen=0)
        
        if dataType == "TAR":
            if actIndex == 0:
                surroTrList = [2, 5, 6, 8, 9, 12, 16, 17, 18, 19, 20, 23, 25, 26, 31, 33, 34, 35, 36, 37, 38,\
                                44, 45, 47, 48, 50, 51, 54, 56, 57, 58, 64, 65, 66, 71, 72, 74, 75, 77, 79]
                if surro:
                    trDataList = list(set(range(len(dataset))).intersection(set(surroTrList)))
                    tsDataList = list(set(range(len(dataset))) - set(trDataList))
                else:
                    tsDataList = list(set(range(len(dataset))).intersection(set(surroTrList)))
                    trDataList = list(set(range(len(dataset))) - set(tsDataList))

        trData.append(torch.utils.data.Subset(dataset, trDataList))
        tsData.append(torch.utils.data.Subset(dataset, tsDataList))
        # print(activity, len(trDataList), len(tsDataList), len(dataset))

    trDataset = torch.utils.data.ConcatDataset(trData) # concatenating dataset lists
    tsDataset = torch.utils.data.ConcatDataset(tsData)

    trLoader = DataLoader(trDataset, batch_size=batchSize, shuffle=False, collate_fn=collate_fn)
    tsLoader = DataLoader(tsDataset, batch_size=batchSize, shuffle=False, collate_fn=collate_fn)
    print("# of tr data:", len(trDataset), "# of ts data:", len(tsDataset))


    maxPatience = 40
    nEpoch = 1000
    LSTMLoss = torch.nn.MSELoss()
    if biDir:
        LSTMName = "BiLSTM"
    else:
        LSTMName = "LSTM"

    modelName = dataType + '_BC_' + LSTMName + "_dS_" + str(dSamp) + "_iL_" + str(inputLen)
    HARNetBCSavePath = './../model/BC/' + modelName + ".cpkt"
    HARNetBC = LSTMNet_BC(input_size=nSubC*nRX,\
                            output_size=nSubC*nRX,\
                            bidirectional=biDir,\
                            hidden_size=nHidden,\
                            num_layers=1,\
                            seq_length=inputLen,\
                            device=device)
    if not fromInit:
        HARNetBC.load_state_dict(torch.load(\
            HARNetBCSavePath, map_location=device, weights_only=True))
    HARNetBC.eval()
    opt = torch.optim.Adam(HARNetBC.parameters(), lr=LR)

    fastConvg = True
    bestLoss = 100.0
    patience = 0

    torch.set_num_threads(1)
    print('save model path:', HARNetBCSavePath)
    for epoch in range(nEpoch):
        runningLoss = 0.0
        HARNetBC.train()
        trNData = 0
        for trData in trLoader:
            trInput, trLabel, trFGM = trData
            opt.zero_grad()
            trInput = torch.stack([trInput[0, i:i+inputLen, :] for i in range(trInput.shape[1]-inputLen)], dim=0)

            trOutput = HARNetBC(trInput)
            trloss = LSTMLoss(trOutput, torch.squeeze(trFGM))
            trloss.backward()
            opt.step()
            runningLoss += trloss.item()
            trNData += trInput.shape[0]
            
        avgTrLoss = runningLoss / trNData
        
        runningLoss = 0.0
        HARNetBC.eval()
        tsNData = 0
        with torch.no_grad():
            for tsData in tsLoader:
                tsInput, tsLabel, tsFGM = tsData
                tsInput = torch.stack([tsInput[0, i:i+inputLen, :]\
                                    for i in range(tsInput.shape[1]-inputLen)], dim=0)
                tsOutput = HARNetBC(tsInput)
                tsloss = LSTMLoss(tsOutput, torch.squeeze(tsFGM))
                runningLoss += tsloss.item()
                tsNData += tsInput.shape[0]
            
            avgTsLoss = runningLoss / tsNData
            print("Epoch: %d, trLoss: %.4f, tsLoss: %.4f" % (epoch, avgTrLoss, avgTsLoss), end=' ')
            
            if bestLoss > avgTsLoss:
                bestLoss = avgTsLoss
                print('saving model', end=' ')
                torch.save(HARNetBC.state_dict(), HARNetBCSavePath)  # saving model with best test accuracy
                patience = 0
            print(' ')

            # early stopping if model converges twice
            patience += 1
            if patience > maxPatience:
                if fastConvg:
                    LR = LR/10
                    opt = torch.optim.Adam(HARNetBC.parameters(), lr=LR)
                    HARNetBC.load_state_dict(torch.load(HARNetBCSavePath, weights_only=True))
                    patience = 0
                    fastConvg = False
                    print('fast convergence ends')
                else:
                    break

    print('Training finished')


if __name__ == "__main__":
    main()