import json
import csv
import argparse
import numpy as np
import pandas as pd
import os

from scipy import signal
import scipy.io as sio
from collections import defaultdict
from glob import glob

def load_csv_data(path, file_name):
    data = pd.read_csv(os.path.join(path, file_name))
    return data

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
    nSubC = 52
    nRX = 2

    TXsampRate = 15.625e6
    CSIsampRate = 100
    TFintervalSingleRate = 3520
    activities = ['run', 'sitstand', 'still', 'turn', 'walk']

    dataPath = dataPathBase + "HAR_SDAR/csv/"
    # dataPath = dataPathBase + "HAR_" + str(dataType) +  "/mat/E3"

    dataDict = {activity:[] for activity in activities}
    for activity in activities:
        dataDict[activity] = defaultdict(list)
    saveDataPath = dataPathBase + "HAR_SDAR/dS_" + str(dSamp) + "/"
    # saveDataPath = dataPathBase + "HAR_" + str(dataType) + "/dS_" + str(dSamp) + "_env/"

    if not os.path.exists(saveDataPath):
        os.makedirs(saveDataPath)

    # print(saveDataPath)
    for subPath in os.walk(dataPath):
        print('processing', subPath[0], subPath[0].split('/')[-1])
        # if subPath[0].split('/')[-1] != 'E3':
        #     continue
        # print(subPath[2])
        subPath[2].sort()
        print(subPath[2])
        for fileIdx, fileName in enumerate(subPath[2]):
            if fileName[-4:] != ".csv":
                continue
            activity = fileName.split('_')[0]
            
            loadedCSV = load_csv_data(subPath[0], fileName).to_numpy()
            # loadedDataComplex = np.array([[complex(s.replace('i', 'j')) for s in row] for row in loadedCSV])
            TFfirstIndices = np.floor(np.array([complex(s.replace('i', 'j')).real\
                           for s in load_csv_data(subPath[0], fileName).columns.to_numpy()]) /\
                           (TXsampRate / CSIsampRate))

            if fileIdx % 2 == 0:
                loadedDataComplex0 = np.array([[complex(s.replace('i', 'j')) for s in row] for row in loadedCSV])
                TFfirstIndices0 = TFfirstIndices

            else:
                loadedDataComplex1 = np.array([[complex(s.replace('i', 'j')) for s in row] for row in loadedCSV])
                TFfirstIndices1 = TFfirstIndices
                sampIndicesUnion = np.union1d(TFfirstIndices0, TFfirstIndices1)

                dataCSI = np.empty((0, nSubC*nRX))
                print(activity, fileName, loadedDataComplex0.shape, loadedDataComplex1.shape)
                for sampIdx in np.unique(sampIndicesUnion):
                    mask0 = np.isin(TFfirstIndices0, sampIdx)
                    mask1 = np.isin(TFfirstIndices1, sampIdx)

                    if any(mask0) and any(mask1):
                        dataCSI = np.append(dataCSI, np.expand_dims(np.concatenate((np.mean(\
                            np.absolute(loadedDataComplex0[:, mask0]), axis=1),\
                            np.mean(np.absolute(loadedDataComplex1[:, mask1]), axis=1)), axis=0), axis=0), axis=0)
                    
                dataCSI_dSamp = dataCSI[::dSamp, :]
                if dataCSI_dSamp.shape[0] < (500 // dSamp):
                    print('skipping', fileName, dataCSI.shape[0])
                    continue

                dataDict[activity]['input'].append(dataCSI_dSamp)
                # print(dataCSI.shape, dataCSI_dSamp.shape)
            # print(activity, dataCSI.shape, type(dataCSI), type(dataDict[activity]['input']))
        
    for activity in activities:
        print(activity, len(dataDict[activity]['input']))
        outputXXFileName = saveDataPath + "xx_" + activity
        np.save(outputXXFileName, np.array(dataDict[activity]['input'], dtype=object), allow_pickle=True)

if __name__ == "__main__":
    main()
