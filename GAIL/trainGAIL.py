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
import models.gail as gail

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

    inputJsonFile = open("./../inputJson/GAIL/" + inputJsonFileName + ".json", "r")
    inputJson = json.load(inputJsonFile)
    dataPathBase = inputJson["dataPathBase"]
    targetModelName = inputJson['targetModelName']
    surroModelName = inputJson['surroModelName']
    trExpDataRatio = inputJson['trExpDataRatio']
    nHiddenGAIL = inputJson["nHiddenGAIL"]
    padLen = inputJson["padLen"]
    inputLen = inputJson["inputLen"]
    dSamp = inputJson["dSamp"]
    trainActs = inputJson["trainActs"]
    fromInit = inputJson["fromInit"]
    trianConfig = inputJson["trainConfig"]
    inputJsonFile.close()
    
    dataType = targetModelName.split('_')[0]
    if dataType == 'TAR':
        fs = 1000 // dSamp
        nSubC = 30
        nRX = 3
        activities = ['bed', 'fall', 'run', 'sitdown', 'standup', 'walk']
        # inputWin = not(modelWin)

    bidirSurro = (surroModelName.split('_')[2] == 'BiLSTM')
    bidirTarget = (targetModelName.split('_')[2] == 'BiLSTM')

    print('Train GAIL, json:', inputJsonFileName, 'device:', device)
    print('Train activites: ', trainActs)
    # load windowed data from csv file
    dataPath = dataPathBase + "HAR_" + dataType +\
        "/dS_" + str(dSamp) + "_pad_" + str(padLen) + "/"

    print("Data:", dataType + ", Dataset path:", dataPath)
    HARNetSurroPath = './../model/selected/' + surroModelName + '.cpkt'
    HARNetSurro = VariableLSTMNet(nClasses=len(activities),\
                    input_size=nSubC*nRX,\
                    bidirectional=bidirSurro,\
                    hidden_size=200,\
                    num_layers=1,\
                    device=device)
    HARNetSurro.load_state_dict(torch.load(\
        HARNetSurroPath, map_location=device, weights_only=True))
    HARNetSurro = HARNetSurro.to(device)
    HARNetSurro.train()

    HARNetTargetPath = './../model/selected/' + targetModelName + '.cpkt'
    HARNetTarget = VariableLSTMNet(nClasses=len(activities),\
                    input_size=nSubC*nRX,\
                    bidirectional=bidirTarget,\
                    hidden_size=200,\
                    num_layers=1,\
                    device=device)
    HARNetTarget.load_state_dict(torch.load(\
        HARNetTargetPath, map_location=device, weights_only=True))
    HARNetTarget = HARNetTarget.to(device)
    HARNetTarget.train()

    print("Surrogate model path: ", HARNetSurroPath)        
    print("Target model path: ", HARNetTargetPath)

    attAmpRatio = 0.1
    dataDict = {file:[] for file in activities}
    for activity in trainActs:
        actIdx = activities.index(activity)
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
    trExpData = list()
    trAgentData = list()
    tsData = list()
    random.seed(1)
    for activity in trainActs:
        dataset = CSIDataset(dataDict[activity],\
                            device,\
                            normalize=True,\
                            nSubC=nSubC,\
                            nRX=nRX,\
                            padLen=0)
        
        if dataType == "TAR":
            # if actIndex == 0:
            surroTrList = [2, 5, 6, 8, 9, 12, 16, 17, 18, 19, 20, 23, 25, 26, 31, 33, 34, 35, 36, 37, 38,\
                            44, 45, 47, 48, 50, 51, 54, 56, 57, 58, 64, 65, 66, 71, 72, 74, 75, 77, 79]
            trDataList = list(set(range(len(dataset))).intersection(set(surroTrList)))
            tsDataList = list(set(range(len(dataset))) - set(trDataList))

            trExpDataList = random.sample(trDataList, int(trExpDataRatio*len(trDataList)))
            trAgentDataList = list(set(trDataList) - set(trExpDataList))
        
        tsData.append(torch.utils.data.Subset(dataset, tsDataList))
        trExpData.append(torch.utils.data.Subset(dataset, trExpDataList))
        trAgentData.append(torch.utils.data.Subset(dataset, trAgentDataList))


    trExpDataset = torch.utils.data.ConcatDataset(trExpData) # concatenating dataset lists
    trAgentDataset = torch.utils.data.ConcatDataset(trAgentData) # concatenating dataset lists
    tsDataset = torch.utils.data.ConcatDataset(tsData)

    trExpLoader = DataLoader(trExpDataset,\
                            batch_size=batchSize,\
                            shuffle=False,\
                            collate_fn=collate_fn)
    trAgentLoader = DataLoader(trAgentDataset,\
                            batch_size=batchSize,\
                            shuffle=False,\
                            collate_fn=collate_fn)
    tsLoader = DataLoader(tsDataset,\
                            batch_size=batchSize,\
                            shuffle=False,\
                            collate_fn=collate_fn)
    print("# of tr exp data:", len(trExpDataset),\
        "# of tr agent data:", len(trAgentDataset),\
        "# of ts data:", len(tsDataset))

    model = gail.varGAIL(state_dim=nSubC*nRX,\
                action_dim=nSubC*nRX,\
                nHidden=nHiddenGAIL,\
                padLen=padLen,\
                inputLen=inputLen,\
                discrete=False,\
                device=device,\
                train_config=trianConfig)

    saveGAILFileName = dataType + "_GAIL" +\
        surroModelName[len(dataType):] +\
        inputJsonFileName[len(dataType):]
    saveGAILdir = './../model/GAIL/'
    print("Saved GAIL model name:", saveGAILFileName)
    if not fromInit:
        model.pi.load_state_dict(torch.load(saveGAILdir + saveGAILFileName + '_pi.cpkt'))
        model.v.load_state_dict(torch.load(saveGAILdir + saveGAILFileName + '_v.cpkt'))
        model.d.load_state_dict(torch.load(saveGAILdir + saveGAILFileName + '_d.cpkt'))
        print('model loaded!')

    model.train(HARNetTarget, trExpLoader, trAgentLoader, tsLoader, saveGAILFileName)

if __name__ == "__main__":
    main()