import argparse
import random
import json
import sys
import os

import numpy as np
import torch
from torch.utils.data import DataLoader

from collections import defaultdict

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
    # optional: train on a subset of the dataset's activities (labels 0..k-1
    # follow this list's order)
    actSubset = inputJson.get("activities")
    # optional (RUAR): use only the first nTXUse TX and nRXUse RX antennas, or the
    # antennas listed in txIdx / rxIdx
    nTXUse = inputJson.get("nTXUse")
    nRXUse = inputJson.get("nRXUse")
    txIdx = inputJson.get("txIdx")
    # optional (TAR, RUAR): read derived features, e.g. "_ratio" -> dS_20_pad_5_ratio/
    dataSuffix = inputJson.get("dataSuffix", "")
    rxIdx = inputJson.get("rxIdx")

    inputJsonFile.close()
        
    if dataType == "TAR":
        fs = 1000
        nSubC = 30
        nTX = 1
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

    elif dataType == 'JAR':
        fs = 320
        nSubC = 30
        nTX = 1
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

    elif dataType == 'RUAR':
        fs = 100
        nSubC = 26
        nTX = 2
        nRX = 2
        padLen = 0
        
        activities = ['run', 'sitstand', 'still', 'turn', 'walk']
        modelWin = False

    # RUAR samples are time x nTX x nRX x subC
    antIdxGiven = txIdx is not None or rxIdx is not None
    antSubset = nTXUse is not None or nRXUse is not None or antIdxGiven
    if antSubset:
        assert dataType == 'RUAR', 'antenna subsets need per-antenna data (RUAR)'
        nTX = nTXUse if nTXUse is not None else nTX
        nRX = nRXUse if nRXUse is not None else nRX
        txIdx = txIdx if txIdx is not None else list(range(nTX))
        rxIdx = rxIdx if rxIdx is not None else list(range(nRX))
        nTX, nRX = len(txIdx), len(rxIdx)
    def sliceAnt(data):
        # keep the chosen antennas, flattened to time x (nTX*nRX*subC) in the
        # same TX-major order as the full array
        if not antSubset:
            return data
        return data[:, txIdx][:, :, rxIdx].reshape(data.shape[0], -1)

    if actSubset is not None:
        assert set(actSubset) <= set(activities), "unknown activity in 'activities'"
        activities = actSubset

    print('TrainLSTM, json:', inputJsonFileName, 'device:', device)
    print('Activities:', activities)
    # load windowed data from csv file
    dataPath = dataPathBase + "HAR_" + dataType + "/"
    if dataType == "TAR":
        dataPath = dataPath + "dS_" + str(dSamp) + "_pad_" + str(padLen) + dataSuffix + "/" 
    elif dataType == 'JAR':
        dataPath = dataPath + "dS_" + str(dSamp) + "/"
    elif dataType == 'SDAR':
        dataPath = dataPath + "dS_" + str(dSamp) + "/" 
    elif dataType == 'RUAR':
        dataPath = dataPath + "dS_" + str(dSamp) + dataSuffix + "/" 

    dataDict = {file:[] for file in activities}
    dataDict_att = {file:[] for file in activities}
    for actIdx, activity in enumerate(activities):
        longestLen = 0
        shortestLen = 10000
        dataDict[activity] = defaultdict(list)
        dataDict_att[activity] = defaultdict(list)

        xxLoadNP = np.load(dataPath + "xx_" + activity + ".npy", allow_pickle=True)
        for dataInd, data in enumerate(xxLoadNP):
            data = sliceAnt(data)
            dataSlide = []
            if data.shape[0] > longestLen:
                longestLen = data.shape[0]
            if data.shape[0] < shortestLen:
                shortestLen = data.shape[0]
            if modelWin:
                dataWin = True
                for i in range(padLen, data.shape[0]-seqLen, slideLen):
                    dataSlide.append(data[i:i+seqLen])
                dataDict[activity]['input'] = dataDict[activity]['input'] + dataSlide
            else:
                dataWin = False
                dataDict[activity]['input'].append(data)
            dataDict[activity]['label'] = actIdx*\
                torch.ones(len(dataDict[activity]['input']), dtype=int, device=device)


        # attack-augmented data only exists for some datasets (e.g., RUAR)
        attPath = dataPath + "xx_" + activity + "_001.npy"
        xxLoadNP_att = np.load(attPath, allow_pickle=True) if os.path.exists(attPath) else []
        for dataInd, data in enumerate(xxLoadNP_att):
            data = sliceAnt(data)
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
                dataDict_att[activity]['input'] = dataDict_att[activity]['input'] + dataSlide
            else:
                dataWin = False
                # print(data.shape)
                dataDict_att[activity]['input'].append(data)
            # dataDict_att[activity]['label'] = actIdx*\
            #     torch.ones(len(dataDict_att[activity]['input']), dtype=int, device=device)

        attPath2 = dataPath + "xx_" + activity + "_20.npy"
        xxLoadNP_att2 = np.load(attPath2, allow_pickle=True) if os.path.exists(attPath2) else []
        for dataInd, data in enumerate(xxLoadNP_att2):
            data = sliceAnt(data)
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
                dataDict_att[activity]['input'] = dataDict_att[activity]['input'] + dataSlide
            else:
                dataWin = False
                # print(data.shape)
                dataDict_att[activity]['input'].append(data)
            dataDict_att[activity]['label'] = actIdx*\
                torch.ones(len(dataDict_att[activity]['input']), dtype=int, device=device)


        print(activity+":", len(dataDict[activity]['input']), \
            'longest:', longestLen, 'shortest:', shortestLen)

    if dataSuffix:
        # derived features (e.g. CSI ratio) can be wider than nTX*nRX*nSubC: size
        # the model from the data (treated as more "links" of nSubC each)
        nFeat = dataDict[activities[0]]['input'][0].shape[-1]
        assert nFeat % (nTX * nSubC) == 0, 'feature width must be a multiple of nTX*nSubC'
        nRX = nFeat // (nTX * nSubC)
        print('features per time step:', nFeat)
        
    if modelWin:
        padLen = 0
    else:
        seqLen = 0
        
    # split data into train and test
    trData = list()
    trData_clean = list()
    tsData = list()
    random.seed(1)
    # augment = CSIStftAug()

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

        dataset_att = CSIDataset(
            dataDict_att[activity],
            device,
            normalize=True,
            nSubC=nSubC,
            nTX=nTX,
            nRX=nRX,
            padLen=padLen,
        )

        if dataType == "JAR":
            padLen = 0
            if modelWin:
                trDataList = random.sample(range(minData), int(0.5*minData))
                tsDataList = list(set(range(minData)) - set(trDataList))
                
                # trDataList = random.sample(range(len(dataset)), int(0.5*len(dataset)))
                # tsDataList = list(set(range(len(dataset))) - set(trDataList))
            else:
                if actIndex == 0:
                    # surroTrList = random.sample(range(len(dataset)), int(0.5*len(dataset)))
                    surroTrList = [275, 1165, 129, 522, 241, 1014, 920, 967, 777, 429, 192,\
                    999, 58, 798, 886, 4, 912, 545, 468, 209, 650, 62, 45, 52, 1108, 18, 780, 443,\
                    864, 59, 1080, 454, 896, 1015, 1132, 477, 707, 472, 448, 941, 593, 44, 852, 1139,\
                    204, 380, 607, 247, 681, 1025, 1171, 1039, 388, 621, 581, 1022, 1034, 805, 70,\
                    983, 497, 827, 848, 354, 751, 1123, 767, 177, 898, 1041, 221, 335, 1066, 1142,\
                    758, 1002, 60, 961, 89, 631, 806, 348, 345, 1028, 464, 25, 408, 1105, 475, 828,\
                    1052, 704, 723, 940, 551, 11, 785, 1049, 264, 1062, 420, 872, 114, 985, 746, 409,\
                    1033, 846, 993, 730, 1137, 708, 3, 678, 938, 57, 470, 362, 370, 187, 1196, 66,\
                    144, 170, 34, 927, 29, 575, 511, 550, 224, 378, 705, 594, 142, 342, 326, 1079,\
                    344, 558, 603, 931, 659, 1016, 970, 233, 48, 638, 791, 703, 862, 385, 529, 222,\
                    519, 1044, 428, 884, 42, 461, 36, 813, 299, 72, 328, 1183, 873, 451, 923, 457,\
                    1178, 808, 657, 1093, 120, 611, 257, 991, 217, 1167, 1053, 313, 1036, 879, 78,\
                    317, 939, 1122, 305, 761, 162, 426, 578, 258, 133, 8, 574, 899, 870, 38, 604,\
                    839, 1046, 1096, 922, 583, 471, 175, 847, 888, 890, 1186, 720, 637, 521, 1000,\
                    387, 205, 355, 101, 210, 587, 690, 918, 1172, 605, 198, 504, 106, 960, 1151, 399,\
                    303, 516, 1071, 17, 333, 626, 892, 411, 921, 288, 1174, 160, 982, 878, 1128, 830,\
                    576, 801, 138, 347, 439, 218, 272, 977, 98, 857, 1147, 560, 352, 936, 903, 942,\
                    1050, 547, 496, 786, 1182, 240, 1078, 742, 41, 86, 136, 173, 1076, 1112, 946, 274,\
                    1191, 340, 614, 518, 861, 261, 376, 346, 1118, 116, 298, 930, 990, 618, 988,732, 500,\
                    949, 1159, 564, 788, 971, 1035, 40, 416, 74, 389, 1185, 807, 150, 1089, 128, 349, 117,\
                    629, 601, 800, 1140, 1166, 584, 563, 229, 579, 83, 273, 373, 302, 577, 934, 1012,\
                    1181, 283, 110, 1126, 46, 1144, 1026, 12, 628, 686, 14, 93, 423, 1001, 845, 1116,\
                    1020, 1189, 245, 804, 600, 431, 165, 118, 1040, 171, 697, 1152, 1009, 1010, 105, 445, 882,\
                    825, 555, 301, 1056, 259, 728, 488, 322, 102, 212, 667, 325, 853, 27, 10, 866, 863, 743,\
                    610, 327, 460, 400, 320, 1113, 64, 65, 324, 615, 466, 1097, 256, 220, 803, 632, 796,\
                    835, 1175, 480, 677, 364, 265, 1169, 554, 1138, 314, 203, 252, 369, 876, 287, 91,\
                    771, 458, 92, 826, 588, 658, 948, 232, 968, 792, 1130, 953, 191, 810, 592, 310, 251,\
                    1064, 103, 557, 962, 1103, 818, 94, 250, 225, 20, 249, 1055, 894, 1193, 900, 1017,\
                    1095, 76, 22, 1179, 822, 297, 367, 505, 799, 157, 1133, 513, 774, 881, 996, 969,\
                    1198, 183, 153, 1077, 817, 312, 109, 726, 526, 616, 300, 1197, 211, 145, 1060, 32,\
                    323, 1109, 688, 566, 706, 979, 182, 306, 975, 1070, 161, 49, 683, 253, 1006, 811,\
                    698, 1030, 440, 562, 1119, 794, 449, 711, 1115, 1104, 405, 1143, 992, 1101, 1156,\
                    24, 661, 1008, 880, 19, 63, 363, 901, 141, 1153, 907, 737, 802, 868, 407, 1098, 410, 176,\
                    627, 932, 239, 944, 7, 181, 541, 772, 512, 1161, 654, 231, 244, 814, 506, 490, 230,\
                    422, 1117, 573, 625, 281, 1069, 709, 73, 523, 377, 163, 646, 208, 319, 1011, 713,\
                    565, 1154, 169, 1111, 608, 87, 126, 620, 831, 860, 386, 180, 159, 700, 436, 997,\
                    994, 53, 1027, 403, 356, 393, 527, 168, 766, 1074, 536, 783, 914, 928, 875, 85, 1065,\
                    1124, 455, 246, 391, 712, 406]
                    
                if surro:
                    trDataList = list(set(range(min(len(dataset), 1200))).intersection(set(surroTrList)))
                    tsDataList = list(set(range(min(len(dataset), 1200))) - set(trDataList))
                else:
                    tsDataList = list(set(range(min(len(dataset), 1200))).intersection(set(surroTrList)))
                    trDataList = list(set(range(min(len(dataset), 1200))) - set(tsDataList))

        elif dataType == "TAR":
            if modelWin:
                trDataList = random.sample(range(len(dataset)), int(0.5*len(dataset)))
                tsDataList = list(set(range(len(dataset))) - set(trDataList))
            else:
                if actIndex == 0:
                    surroTrList = [2, 5, 6, 8, 9, 12, 16, 17, 18, 19, 20, 23, 25, 26, 31, 33, 34, 35, 36, 37, 38,\
                                44, 45, 47, 48, 50, 51, 54, 56, 57, 58, 64, 65, 66, 71, 72, 74, 75, 77, 79]
                    # the split is shared by all activities, so bound it by the
                    # shortest one (not whichever activity happens to be first)
                    nSplitData = min(len(dataDict[act]['input']) for act in activities)
                    if surro:
                        trDataList = list(set(range(nSplitData)).intersection(set(surroTrList)))
                        tsDataList = list(set(range(nSplitData)) - set(trDataList))
                    else:
                        tsDataList = list(set(range(nSplitData)).intersection(set(surroTrList)))
                        trDataList = list(set(range(nSplitData)) - set(tsDataList))

        elif dataType == "RUAR":
            if modelWin:
                trDataList = random.sample(range(len(dataset)), int(0.5*len(dataset)))
                tsDataList = list(set(range(len(dataset))) - set(trDataList))
            else:
                surroTrList = [2, 5, 6, 9, 12, 16, 18, 19, 20, 25, 26, 31, 34, 35, 36, 37, 38,\
                            44, 47, 48, 50, 51, 56, 57, 58, 64, 65, 66, 69, 70]

                # filteredList = []
                # if actIndex == 0:
                #     filteredList = [1, 11, 14, 22, 27, 29, 39, 43, 46, 49, 52, 60]
                # elif actIndex == 1:
                #     filteredList = [3, 15, 22, 24, 27, 29, 32, 43, 55, 59, 67, 68]
                # elif actIndex == 2:
                #     filteredList = [0, 1, 4, 10, 15, 24, 29, 43, 59, 61, 67, 68]
                # elif actIndex == 3:
                #     filteredList = [3, 10, 21, 22, 39, 43, 46, 53, 60, 62, 63, 68]
                # elif actIndex == 4:
                #     filteredList = [10, 14, 22, 27, 29, 32, 39, 40, 42, 43, 68, 71]

                if surro:
                    trDataList = list(set(range(len(dataset))).intersection(set(surroTrList)))
                    tsDataList = list(set(range(len(dataset))) - set(trDataList))
                    # tsDataList = list(set(range(len(dataset))) - set(filteredList))
                else:
                    tsDataList = list(set(range(len(dataset))).intersection(set(surroTrList)))
                    trDataList = list(set(range(len(dataset))) - set(tsDataList))
                    # tsDataList = list(set(range(len(dataset))) - set(tsDataList))


        trData_clean = torch.utils.data.Subset(dataset, trDataList)
        tsData.append(torch.utils.data.Subset(dataset, tsDataList))
        trData.append(torch.utils.data.ConcatDataset([trData_clean, dataset_att]))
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

    LSTMLoss = torch.nn.CrossEntropyLoss(label_smoothing=0.1)
    maxPatience = 200
    nEpoch = 1000

    if surro:
        modelName = dataType + '_surro_' + targetType + "_dS_" + str(dSamp)
    else:
        modelName = dataType + "_target_" + targetType + "_dS_" + str(dSamp)
    if actSubset is not None:
        # modelSuffix tells apart models trained on different subsets of equal size
        modelName = modelName + inputJson.get("modelSuffix", '_' + str(len(activities)) + 'act')
    if antSubset:
        modelName = modelName + '_' + str(nTX) + 'x' + str(nRX)
        if antIdxGiven:
            # e.g. _1x1_t1r0: which TX / RX antennas were used
            modelName = modelName + '_t' + ''.join(map(str, txIdx)) + 'r' + ''.join(map(str, rxIdx))
    modelName = modelName + dataSuffix

    # if dataWin:
    #     modelName = modelName + '_win_Bi'
    HARNetSavePath = './model/LSTM/' + modelName + ".cpkt"

    if modelWin:
        if targetType == 'survey':
            HARNet = LSTMNet(nClasses=len(activities),\
                input_size=nTX*nRX*nSubC,\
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
                        input_size=nTX*nRX*nSubC,\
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

    def make_fgm_examples(model, x, y, loss_fn, epsilon):
        """
        x: (batch, T, feat)
        y: (batch,)
        epsilon: perturbation size
        """
        x_adv = x.detach().clone().requires_grad_(True)

        model.zero_grad()
        out = model(x_adv)
        loss = loss_fn(out, y)
        loss.backward()

        grad = x_adv.grad.detach()
        grad_flat = grad.view(grad.size(0), -1)
        grad_norm = torch.norm(grad_flat, p=2, dim=1).view(-1, 1, 1).to(device) + 1e-8

        perturb = epsilon * grad / grad_norm

        x_fgm = (x + perturb).detach()
        return x_fgm

    torch.set_num_threads(1)
    print('save model path:', HARNetSavePath)
    for epoch in range(nEpoch):
        runningLoss = 0.0
        HARNet.train()
        for trData in trLoader:
            if modelWin:
                trInput = trData['input']
                trLabel = trData['label']
            else:
                trInput, trLabel = trData
                trInput = trInput[:, padLen:, :]
            # trInput = augment(trInput)

            trInput = trInput.to(device)
            trLabel = trLabel.to(device)

            if 'adv' not in targetType:
                opt.zero_grad()
                trOutput = HARNet(trInput)
                trloss = LSTMLoss(trOutput, trLabel)
                trloss.backward()
                opt.step()
                runningLoss += trloss.item()

            # --------------------------
            # (B) BiLSTM_adv: use FGM for adversarial training
            # --------------------------
            else:
                x_fgm = make_fgm_examples(
                    HARNet,
                    trInput,
                    trLabel,
                    LSTMLoss,
                    0.1
                )
                opt.zero_grad()
                out_clean = HARNet(trInput)
                out_adv   = HARNet(x_fgm)

                loss_clean = LSTMLoss(out_clean, trLabel)
                loss_adv   = LSTMLoss(out_adv, trLabel)

                trloss = 0.5 * loss_clean + 0.5 * loss_adv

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