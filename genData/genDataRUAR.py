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

    nSubC = 26
    nTX = 2
    nRX = 2
    activities = ['walk', 'run', 'sitstand', 'turn', 'still']

    dataPath = dataPathBase + "HAR_RUAR/mat"

    dataDict = {activity:[] for activity in activities}
    for activity in activities:
        dataDict[activity] = defaultdict(list)
    saveDataPath = dataPathBase + "HAR_RUAR/dS_" + str(dSamp) + "/"

    if not os.path.exists(saveDataPath):
        os.makedirs(saveDataPath)

    for subPath in os.walk(dataPath):
        print('processing', subPath[0], subPath[0].split('/')[-1])
        for fileName in subPath[2]:
            if fileName[-4:] != ".mat":
                continue
            activity = fileName.split('_')[0]
            loadedMat = sio.loadmat(subPath[0] + '/' + fileName)['ch_est_LLTF_GNU_filled']

            dataCSI = np.permute_dims(np.absolute(loadedMat), axes=(0, 2, 1, 3)) # time * nTX * nRX * subC
            dataCSI_dSamp = dataCSI[::dSamp, :, :, :]
            if dataCSI_dSamp.shape[0] == 0:
                print('skipping', fileName, dataCSI.shape[0])
                continue

            dataDict[activity]['input'].append(dataCSI_dSamp)
        
    for activity in activities:
        outputXXFileName = saveDataPath + "xx_" + activity
        np.save(outputXXFileName, np.array(dataDict[activity]['input']))

if __name__ == "__main__":
    main()
