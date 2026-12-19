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
import GAIL.models.gail as gail

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('-i', "--inputJson", type=str, help='input JSON filename')
    parser.add_argument('-c', "--cuda", type=int, default=0, help='cuda device number')
    
    args = parser.parse_args()
    inputJsonFileName = args.inputJson
    cudaDeviceNumber = args.cuda

    if cudaDeviceNumber >= 0:
        device = torch.device("cuda:" + str(cudaDeviceNumber))
        torch.cuda.set_device(cudaDeviceNumber)
    else:
        device = torch.device("cpu")

    inputJsonFile = open("./inputJson/GAIL/" + inputJsonFileName + ".json", "r")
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
    trainConfig = inputJson["trainConfig"]
    # optional: activities the surrogate was trained on (its label order)
    surroActs = inputJson.get("surroActs")
    # optional (RUAR): use only the first nTXUse TX and nRXUse RX antennas, or the
    # antennas listed in txIdx / rxIdx
    nTXUse = inputJson.get("nTXUse")
    nRXUse = inputJson.get("nRXUse")
    txIdx = inputJson.get("txIdx")
    rxIdx = inputJson.get("rxIdx")
    inputJsonFile.close()
    
    dataType = targetModelName.split('_')[0]
    if dataType == 'TAR':
        fs = 1000 // dSamp
        nSubC = 30
        nTX = 1
        nRX = 3
        activities = ['bed', 'fall', 'run', 'sitdown', 'standup', 'walk']
        # inputWin = not(modelWin)
    elif dataType == 'JAR':
        fs = 320
        nSubC = 30
        nTX = 1
        nRX = 3
        activities = ['still', 'fall', 'walk', 'turn', 'sitstand', 'pickup']
        # padLen = 0
    elif dataType == 'SDAR':
        fs = 320
        nSubC = 52
        nTX = 1
        nRX = 2
        activities = ['run', 'sitstand', 'still', 'turn', 'walk']
    elif dataType == 'RUAR':
        fs = 100
        nSubC = 26
        nTX = 2
        nRX = 2
        activities = ['run', 'sitstand', 'still', 'turn', 'walk']

        # padLen = 0

    # labels (and the expert FGM) live in the surrogate's class space
    if surroActs is not None:
        assert set(surroActs) <= set(activities), 'unknown activity in surroActs'
        assert set(trainActs) <= set(surroActs), 'trainActs must be surrogate activities'
        activities = surroActs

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

    bidirSurro = (surroModelName.split('_')[2] == 'BiLSTM')
    bidirTarget = (targetModelName.split('_')[2] == 'BiLSTM')

    print('Train GAIL, json:', inputJsonFileName, 'device:', device)
    print('Train activites: ', trainActs)
    # load windowed data from csv file
    if dataType == 'TAR':
        dataPath = dataPathBase + "HAR_" + dataType +\
            "/dS_" + str(dSamp) + "_pad_" + str(padLen) + "/"
    elif dataType == 'JAR':
        dataPath = dataPathBase + "HAR_" + dataType +\
            "/dS_" + str(dSamp) + "_NLOS/"        
    elif dataType == 'SDAR' or dataType == 'RUAR':
        dataPath = dataPathBase + "HAR_" + dataType +\
            "/dS_" + str(dSamp) + "/"        

    print("Data:", dataType + ", Dataset path:", dataPath)
    HARNetSurroPath = './model/selected/' + surroModelName + '.cpkt'
    HARNetSurro = VarLSTMNet(nClasses=len(activities),\
                    input_size=nTX*nRX*nSubC,\
                    bidirectional=bidirSurro,\
                    hidden_size=200,\
                    num_layers=1,\
                    device=device)
    HARNetSurro.load_state_dict(torch.load(\
        HARNetSurroPath, map_location=device, weights_only=True))
    HARNetSurro = HARNetSurro.to(device)
    HARNetSurro.train()

    HARNetTargetPath = './model/selected/' + targetModelName + '.cpkt'
    HARNetTarget = VarLSTMNet(nClasses=len(activities),\
                    input_size=nTX*nRX*nSubC,\
                    bidirectional=bidirTarget,\
                    hidden_size=200,\
                    num_layers=1,\
                    device=device)
    HARNetTarget.load_state_dict(torch.load(\
        HARNetSurroPath, map_location=device, weights_only=True))
    HARNetTarget = HARNetTarget.to(device)
    HARNetTarget.train()

    print("Surrogate model path: ", HARNetSurroPath)        
    print("Target model path: ", HARNetSurroPath)
    # print("Target model path: ", HARNetTargetPath)

    attAmpRatio = 0.1
    dataDict = {file:[] for file in activities}
    for activity in trainActs:
        actIdx = activities.index(activity)
        longestLen = 0
        shortestLen = 10000
        dataDict[activity] = defaultdict(list)

        xxLoadNP = np.load(dataPath + "xx_" + activity + ".npy", allow_pickle=True)
        for data in xxLoadNP:
            data = sliceAnt(data)
            if data.shape[0] > longestLen:
                longestLen = data.shape[0]
            if data.shape[0] < shortestLen:
                shortestLen = data.shape[0]
            # print(data.shape)
            dataDict[activity]['input'].append(data)

            if nTX > 1:
                FGM = torch.squeeze(getFGM(torch.flatten(torch.from_numpy(data[padLen:, :]), start_dim=1)\
                                .float().unsqueeze(0).to(device),\
                            torch.tensor(actIdx).unsqueeze(0).to(device),\
                            HARNetSurro))
            else:
                FGM = torch.squeeze(getFGM(torch.from_numpy(data[padLen:, :])\
                                .float().unsqueeze(0).to(device),\
                            torch.tensor(actIdx).unsqueeze(0).to(device),\
                            HARNetSurro))
            # FGM = attAmpRatio * FGM *\
            #     LA.norm(torch.from_numpy(data[padLen:, :])) / LA.norm(FGM)
            # print(data.shape, LA.norm(torch.from_numpy(data[padLen:, :])), LA.norm(FGM))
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
    for actIdx, activity in enumerate(trainActs):
        dataset = CSIDataset(dataDict[activity],\
                            device,\
                            normalize=True,\
                            nSubC=nSubC,\
                            nTX=nTX,\
                            nRX=nRX,\
                            padLen=0)
        
        if dataType == "TAR":
            # if actIndex == 0:
            surroTrList = [2, 5, 6, 8, 9, 12, 16, 17, 18, 19, 20, 23, 25, 26, 31, 33, 34, 35, 36, 37, 38,\
                            44, 45, 47, 48, 50, 51, 54, 56, 57, 58, 64, 65, 66, 71, 72, 74, 75, 77, 79]
            trDataList = list(set(range(len(dataset))).intersection(set(surroTrList)))
            tsDataList = list(set(range(len(dataset))) - set(trDataList))

        elif dataType == "JAR":
            # padLen = 0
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
                1191, 340, 614, 518, 861, 261, 376, 346, 1118, 116, 298, 930, 990, 618, 988, 732, 500,\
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

            # trDataList = list(set(range(min(len(dataset), 1200))).intersection(set(surroTrList)))
            # tsDataList = list(set(range(min(len(dataset), 1200))) - set(trDataList))

            trDataList = list(set(range(min(len(dataset), 400))).intersection(set(surroTrList)))
            tsDataList = list(set(range(min(len(dataset), 400))) - set(trDataList))
        
        elif dataType == "SDAR":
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
                1191, 340, 614, 518, 861, 261, 376, 346, 1118, 116, 298, 930, 990, 618, 988, 732, 500,\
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

            # trDataList = list(set(range(min(len(dataset), 1200))).intersection(set(surroTrList)))
            # tsDataList = list(set(range(min(len(dataset), 1200))) - set(trDataList))

            trDataList = list(set(range(min(len(dataset), 400))).intersection(set(surroTrList)))
            tsDataList = list(set(range(min(len(dataset), 400))) - set(trDataList))


        elif dataType == "RUAR":
            surroTrList = [2, 5, 6, 9, 12, 16, 18, 19, 20, 25, 26, 31, 34, 35, 36, 37, 38,\
                        44, 47, 48, 50, 51, 56, 57, 58, 64, 65, 66, 69, 70]
            surroTsList = list(set(range(len(dataset))) - set(surroTrList))

            filteredList = []
            if actIdx == 0:
                filteredList = [1, 11, 14, 22, 27, 29, 39, 43, 46, 49, 52, 60]
            elif actIdx == 1:
                filteredList = [3, 15, 22, 24, 27, 29, 32, 43, 55, 59, 67, 68]
            elif actIdx == 2:
                filteredList = [0, 1, 4, 10, 15, 24, 29, 43, 59, 61, 67, 68]
            elif actIdx == 3:
                filteredList = [3, 10, 21, 22, 39, 43, 46, 53, 60, 62, 63, 68]
            elif actIdx == 4:
                filteredList = [10, 14, 22, 27, 29, 32, 39, 40, 42, 43, 68, 71]

            trDataList = list(set(range(len(dataset))).intersection(set(surroTrList)))
            tsDataList = list(set(surroTsList) - set(filteredList))
            # tsDataList = list(set(range(len(dataset))) - set(trDataList))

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

    model = gail.varGAIL(state_dim=nTX*nRX*nSubC,\
                action_dim=nTX*nRX*nSubC,\
                nHidden=nHiddenGAIL,\
                padLen=padLen,\
                inputLen=inputLen,\
                discrete=False,\
                device=device,\
                nTX=nTX,\
                train_config=trainConfig)

    saveGAILFileName = dataType + "_GAIL" +\
        surroModelName[len(dataType):] +\
        inputJsonFileName[len(dataType):]
    saveGAILdir = './model/GAIL/'
    print("Saved GAIL model name:", saveGAILFileName)
    if not fromInit:
        model.pi.load_state_dict(torch.load(saveGAILdir + saveGAILFileName + '_pi.cpkt',\
                                            weights_only=True,\
                                            map_location=device))
        model.v.load_state_dict(torch.load(saveGAILdir + saveGAILFileName + '_v.cpkt',\
                                            weights_only=True,\
                                            map_location=device))
        model.d.load_state_dict(torch.load(saveGAILdir + saveGAILFileName + '_d.cpkt',\
                                            weights_only=True,\
                                            map_location=device))
        print('model loaded!')

    model.train(HARNetTarget, trExpLoader, trAgentLoader, tsLoader, saveGAILFileName)

if __name__ == "__main__":
    main()