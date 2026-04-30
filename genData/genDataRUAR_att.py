import json
import csv
import argparse
import numpy as np
import os

from scipy import signal
import scipy.io as sio
from collections import defaultdict
from glob import glob

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('-i', "--inputJson", type=str, help='input JSON filename')

    args = parser.parse_args()
    inputJsonFileName = args.inputJson
    inputJsonFile = open("./inputJson/genData/" + inputJsonFileName + ".json", "r")
    inputJson = json.load(inputJsonFile)
    dataPathBase = inputJson["dataPathBase"]
    dataType = inputJson["dataType"]
    dSamp = inputJson["dSamp"]
    inputJsonFile.close()

    fs = 320 # 320 kHz
    nSubC = 26
    nTX = 2
    nRX = 2
    activities = ['walk', 'run', 'sitstand', 'turn', 'still']
    # PSRs = ['100', '010', '001']
    PSRs = ['20', '15', '10', '4', '2', '0']

    dataPath = dataPathBase + "HAR_RUAR/mat_att_r1"
    # dataPath = dataPathBase + "HAR_" + str(dataType) +  "/mat/E3"

    dataDict = {activity:defaultdict(list) for activity in activities}
    for activity in activities:
        for PSR in PSRs:
            dataDict[activity][PSR] = defaultdict(list)
    saveDataPath = dataPathBase + "HAR_RUAR/dS_" + str(dSamp) + "/"
    # saveDataPath = dataPathBase + "HAR_" + str(dataType) + "/dS_" + str(dSamp) + "_env/"

    if not os.path.exists(saveDataPath):
        os.makedirs(saveDataPath)

    # print(saveDataPath)
    for subPath in os.walk(dataPath):
        print('processing', subPath[0], subPath[0].split('/')[-1])
        # if subPath[0].split('/')[-1] != 'E3':
        #     continue
        for fileName in subPath[2]:
            if fileName[-4:] != ".mat":
                continue
            parts = fileName.replace('.mat', '').split('_')
            activity = fileName.split('_')[0]
            # PSR = fileName.split('_')[2][:3]
            PSR = parts[2][1:]
            print('  ', fileName, activity, PSR)
            loadedMat = sio.loadmat(subPath[0] + '/' + fileName)['H']
            # print(loadedMat.shape)

            dataCSI = np.permute_dims(np.absolute(loadedMat), axes=(0, 2, 1, 3)) # time * nTX * nRX * subC
            dataCSI_dSamp = dataCSI[::dSamp, :, :, :]
            if dataCSI_dSamp.shape[0] == 0:
                print('skipping', fileName, dataCSI.shape[0])
                continue
            # print(dataCSI.shape, dataCSI_dSamp.shape)

            dataDict[activity][PSR]['input'].append(dataCSI_dSamp)
            # print(activity, dataCSI.shape, type(dataCSI), type(dataDict[activity]['input']))
        
    for activity in activities:
        for PSR in PSRs:
            # print(activity, PSR, len(dataDict[activity][PSR]['input']), dataDict[activity][PSR]['input'][0].shape)
            outputXXFileName = saveDataPath + "xx_" + activity + "_" + PSR + ".npy"
            np.save(outputXXFileName, np.array(dataDict[activity][PSR]['input'], dtype=object), allow_pickle=True)

if __name__ == "__main__":
    main()
