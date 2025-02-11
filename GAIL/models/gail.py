import numpy as np
import torch
import sys

from torch.nn import Module

from GAIL.models.nets import PolicyNetwork, ValueNetwork, Discriminator
from GAIL.utils.funcs import get_flat_grads, get_flat_params, set_params, \
    conjugate_gradient, rescale_and_linesearch

if torch.cuda.is_available():
    from torch.cuda import FloatTensor
    torch.set_default_tensor_type(torch.cuda.FloatTensor)
else:
    from torch import FloatTensor
sys.path.append('./../../')
from utils.utilities import *
from utils.utilitiesDL import *


class varGAIL(Module):
    def __init__(
        self,
        state_dim,
        action_dim,
        nHidden,
        padLen,
        inputLen,
        discrete,
        device,
        train_config=None
    ) -> None:
        super().__init__()

        self.state_dim = state_dim
        self.action_dim = action_dim
        self.nHidden = nHidden
        self.discrete = discrete
        self.padLen = padLen
        self.inputLen = inputLen
        self.device = device
        self.train_config = train_config

        self.pi = PolicyNetwork(self.state_dim*self.inputLen,\
                                self.action_dim,\
                                self.nHidden,\
                                self.discrete,\
                                self.device)
        self.v = ValueNetwork(self.state_dim*self.inputLen,\
                            self.nHidden,\
                            self.device)
        self.d = Discriminator(self.state_dim*self.inputLen,\
                            self.action_dim,\
                            self.nHidden,\
                            self.discrete,\
                            self.device)

    def get_networks(self):
        return [self.pi, self.v]

    def act(self, state):
        self.pi.eval()
        state = FloatTensor(state)
        distb = self.pi(state)
        action = distb.sample()
        # action = distb.sample().detach().cpu().numpy()

        return action

    def train(self, HARTargetNet, trExpLoader, trAgentLoader, tsLoader, saveFileName):
        num_iters = self.train_config["num_iters"]
        lambda_ = self.train_config["lambda"]
        gae_gamma = self.train_config["gae_gamma"]
        gae_lambda = self.train_config["gae_lambda"]
        eps = self.train_config["epsilon"]
        max_kl = self.train_config["max_kl"]
        cg_damping = self.train_config["cg_damping"]
        opt_d_LR = self.train_config["opt_d_LR"]
        normalize_advantage = self.train_config["normalize_advantage"]

        opt_d = torch.optim.Adam(self.d.parameters(), lr=opt_d_LR)

        nDataTrExp = 0
        for _ in trExpLoader:
            nDataTrExp += 1
        nDataTrAgent = 0
        for _ in trAgentLoader:
            nDataTrAgent += 1
        nDataTs = 0
        for _ in tsLoader:
            nDataTs += 1
        print('nDataTrExp:', nDataTrExp,\
              'nDataTrAgent:', nDataTrAgent,\
              'nDataTs:', int(nDataTs),\
              'inputLen:', self.inputLen)
        
        attAmpRatioList = [1e-6, 2e-2, 5e-2, 0.1, 0.2, 0.5, 1, 2]
        
        print("----White-box attack performance (Expert)----")
        print('[ampRatio, Acc.]:', end=' ')
        lineBreakCount = 0
        for attAmpRatio in attAmpRatioList:
            accAmpTrAgent = getAcc(trAgentLoader,\
                                    HARTargetNet,\
                                    HARTargetNet,\
                                    1,\
                                    1,\
                                    remoteAtt=True,\
                                    inputLen=self.inputLen,\
                                    attAmpRatio=attAmpRatio,\
                                    attType='whiteFGM')
            accAmpTrExp = getAcc(trExpLoader,\
                                    HARTargetNet,\
                                    HARTargetNet,\
                                    1,\
                                    1,\
                                    remoteAtt=True,\
                                    inputLen=self.inputLen,\
                                    attAmpRatio=attAmpRatio,\
                                    attType='whiteFGM')
            accAmpTr = (accAmpTrAgent * nDataTrAgent + accAmpTrExp * nDataTrExp) /\
                        (nDataTrAgent + nDataTrExp)

            print('[{0}, {1:.1f}]'.format(attAmpRatio, 100*accAmpTr), end=' ')
            lineBreakCount += 1
            if lineBreakCount == 8 and lineBreakCount != len(attAmpRatioList):
                print('')
                lineBreakCount = -1
        if lineBreakCount != 0:
            print('')
        
        print('----Random noise attack performance----')
        print('[ampRatio, Acc.]:', end=' ')
        lineBreakCount = 0
        for attAmpRatio in attAmpRatioList:
            accAmpTrAgent = getAcc(trAgentLoader,\
                                    HARTargetNet,\
                                    HARTargetNet,\
                                    1,\
                                    1,\
                                    remoteAtt=True,\
                                    attAmpRatio=attAmpRatio,\
                                    attType='random',\
                                    inputLen=self.inputLen)
            accAmpTrExp = getAcc(trExpLoader,\
                                    HARTargetNet,\
                                    HARTargetNet,\
                                    1,\
                                    1,\
                                    remoteAtt=True,\
                                    attAmpRatio=attAmpRatio,\
                                    attType='random',\
                                    inputLen=self.inputLen)
            accAmpTr = (accAmpTrAgent * nDataTrAgent + accAmpTrExp * nDataTrExp) /\
                        (nDataTrAgent + nDataTrExp)

            print('[{0}, {1:.1f}]'.format(attAmpRatio, 100*accAmpTr), end=' ')
            lineBreakCount += 1
            if lineBreakCount == 8 and lineBreakCount != len(attAmpRatioList):
                print('')
                lineBreakCount = -1
        if lineBreakCount != 0:
            print('')

        # print("GAIL training starts!")
        # bestAcc = [1.001, 1.001, 1.001]
        # accHistory = np.zeros((num_iters, len(noiseAmpRatioList)))
        # scoreVHistory = np.zeros((num_iters, 3)) # 0:agentScore, 1:expScore, 2:v
        # for iIter in range(num_iters):
        #     if lineBreakCount != 0 and iIter!= 0:
        #         print('')
        #     print('It {}'.format(iIter), end=' ')

        #     obs = []
        #     acts = []
        #     rets = []
        #     advs = []
        #     gms = []
        #     agentScores = []

        #     correct = [0. for _ in noiseAmpRatioList]
        #     for trAgentData in trAgentLoader:
        #         seqLength = trAgentData['obs'].shape[1] - self.padLen
        #         obsData = torch.Tensor().to(self.device)
        #         for inputIndex in range(self.inputLenTime):
        #             obsData = torch.cat((obsData, trAgentData['obs']\
        #                     [:, self.padLen - self.inputLenTime + inputIndex - self.delayLen + 1:\
        #                     self.padLen - self.inputLenTime + inputIndex - self.delayLen + seqLength + 1, :]), dim=2)
        #         # obsData = torch.cat((obsData, trAgentData['obs'][:, padLen:, :]), dim=2)
        #         obsDataSq = torch.squeeze(obsData, 0)
        #         actsDataSq = self.act(obsDataSq)
        #         actsData = torch.unsqueeze(actsDataSq, 0)

        #         obs.append(obsDataSq)
        #         acts.append(actsDataSq)
        #         agentScores.append(self.d.get_logits(obsDataSq, actsDataSq))

        #         gmsData = torch.pow(gae_gamma, torch.arange(seqLength)).to(self.device)
        #         lmbsData = torch.pow(gae_lambda, torch.arange(seqLength)).to(self.device)
        #         costsData = (-1) * torch.log(self.d(obsDataSq, actsDataSq)).squeeze().detach()
        #         discCostsData = gmsData * costsData
        #         discRetsData = torch.flip(torch.flip(\
        #                 discCostsData.to(self.device), dims=[0]).cumsum(dim=0), dims=[0])
        #         retsData = discRetsData / gmsData

        #         self.v.eval()
        #         currVals = self.v(obsDataSq).detach()
        #         nextVals = torch.cat((self.v(obsDataSq)[1:], torch.zeros(1, 1, device=self.device)))
        #         deltasData = costsData.unsqueeze(-1) + gae_gamma * nextVals - currVals
        #         advsData = FloatTensor([
        #                 ((gmsData * lmbsData)[:seqLength - j].unsqueeze(-1) * deltasData[j:]).sum()
        #                 for j in range(seqLength)]).to(self.device)
                
        #         gms.append(gmsData)
        #         rets.append(retsData)
        #         advs.append(advsData)

        #     if normalize_advantage:
        #         advFlatten = torch.Tensor().to(self.device)
        #         for adv in advs:
        #             advFlatten = torch.cat((advFlatten, adv))

        #         advFlatten = (advFlatten - advFlatten.mean()) / advFlatten.std()
        #         cumIndex = 0
                
        #         advsNorm = []
        #         for adv in advs:
        #             advsNorm.append(advFlatten[cumIndex:cumIndex+len(adv)])
        #             cumIndex += len(adv)
        #         advs = advsNorm

        #     self.d.train()
        #     expObs = []
        #     expActs = []
        #     expScores = []
        #     for trExpData in trExpLoader:
        #         seqLength = trExpData['obs'].shape[1] - self.padLen
        #         expObsData = torch.Tensor().to(self.device)
        #         for inputIndex in range(self.inputLenTime):
        #             expObsData = torch.cat((expObsData, trExpData['obs']\
        #                     [:, self.padLen - self.inputLenTime + inputIndex - self.delayLen + 1:\
        #                     self.padLen - self.inputLenTime + inputIndex - self.delayLen + seqLength + 1, :]), dim=2)
        #         # expObsData = torch.cat((expObsData, trExpData['obs'][:, padLen:, :]), dim=2)
        #         expObsDataSq = torch.squeeze(expObsData, 0)
        #         expActsDataSq = self.act(expObsDataSq)

        #         expObs.append(expObsDataSq)
        #         expActs.append(expActsDataSq)
        #         expScores.append(self.d.get_logits(expObsDataSq, expActsDataSq))
            
        #     opt_d.zero_grad()
        #     lossAgent = 0
        #     meanScoreAgent = []
        #     for agentScore in agentScores:
        #         lossAgent += torch.nn.functional.binary_cross_entropy_with_logits(\
        #             agentScore, torch.ones_like(agentScore))
        #         meanScoreAgent.append(agentScore.mean().item())
        #     lossExp = 0
        #     meanScoreExp = []
        #     for expScore in expScores:
        #         lossExp += torch.nn.functional.binary_cross_entropy_with_logits(\
        #             expScore, torch.zeros_like(expScore))
        #         meanScoreExp.append(expScore.mean().item())
        #     loss = (lossAgent / len(agentScores)) + (lossExp / len(expScores))
        #     loss.backward()
        #     opt_d.step()
            
        #     print('d_sc: {0:.2f}, {1:.2f}'.format\
        #           ((sum(meanScoreAgent) / len(meanScoreAgent)), (sum(meanScoreExp) / len(meanScoreExp))), end=' ')
        #     scoreVHistory[iIter, 0] = (sum(meanScoreAgent) / len(meanScoreAgent))
        #     scoreVHistory[iIter, 1] = (sum(meanScoreExp) / len(meanScoreExp))

        #     del expScores, agentScores

        #     self.v.train()
        #     vList = []
        #     for obsData, retsData, actsData, advsData, gmsData in zip(obs, rets, acts, advs, gms):
        #         old_params = get_flat_params(self.v).detach()
        #         old_v = self.v(obsData).detach()

        #         def constraint():
        #             return ((old_v - self.v(obsData)) ** 2).mean()

        #         grad_diff = get_flat_grads(constraint(), self.v)

        #         def Hv(v):
        #             hessian = get_flat_grads(torch.dot(grad_diff, v), self.v).detach()
        #             return hessian

        #         g = get_flat_grads(
        #             ((-1) * (self.v(obsData).squeeze() - retsData) ** 2).mean(), self.v).detach()
        #         vList.append(((-1) * (self.v(obsData).squeeze() - retsData) ** 2).mean().item())

        #         s = conjugate_gradient(Hv, g).detach()

        #         Hs = Hv(s).detach()
        #         alpha = torch.sqrt(2 * eps / torch.dot(s, Hs))
        #         # print('alpha:', alpha, 's:', s[:10])
        #         new_params = old_params + alpha * s

        #         # print('v:', ((-1) * (self.v(obsData).squeeze() - retsData) ** 2).mean())
        #         set_params(self.v, new_params)
            
        #         # print('v: {0:.1f}'.format(sum(vList)/len(vList)), end=' ')
        #         scoreVHistory[iIter, 2] = sum(vList)/len(vList)

        #         self.pi.train()
        #         old_params = get_flat_params(self.pi).detach()
        #         old_distb = self.pi(obsData)
        #         # print(old_distb.mean.detach(), old_distb.covariance_matrix.sum(-1).detach(), end=' ')
        #         # print('old:{0:.3f}'.format(old_distb.log_prob(actsData).detach().mean().item()), end=' ')

        #         def L():
        #             distb = self.pi(obsData)
        #             # print('distb: {0:.3f}, {1:.3f}'.format(torch.mean(distb.mean).item(), torch.mean(distb.covariance_matrix).item()), end=' ')
        #             # print('distb:', distb.mean, distb.covariance_matrix.sum(-1), end=' ')
        #             return (advsData * torch.exp(distb.log_prob(actsData)
        #                         - old_distb.log_prob(actsData).detach())).mean()

        #         def kld():
        #             distb = self.pi(obsData)
        #             old_mean = old_distb.mean.detach()
        #             old_cov = old_distb.covariance_matrix.sum(-1).detach()
        #             mean = distb.mean
        #             cov = distb.covariance_matrix.sum(-1)
        #             return (0.5) * ((old_cov / cov).sum(-1)
        #                     + (((old_mean - mean) ** 2) / cov).sum(-1)
        #                     - self.action_dim
        #                     + torch.log(cov).sum(-1)
        #                     - torch.log(old_cov).sum(-1)).mean()

        #         grad_kld_old_param = get_flat_grads(kld(), self.pi)

        #         def Hv(v):
        #             hessian = get_flat_grads(torch.dot(grad_kld_old_param, v), self.pi).detach()
        #             return hessian + cg_damping * v

        #         g = get_flat_grads(L(), self.pi).detach()
        #         # if torch.isnan(g).sum() > 0:
        #         #     print('nanCount g:', torch.isnan(g).sum().item(), 'L:', torch.isnan(L()).sum().item())
        #         # print('before {0:.2f}'.format(L().detach().item()), end=' ')
        #         s = conjugate_gradient(Hv, g).detach()
        #         Hs = Hv(s).detach()
        #         new_params = rescale_and_linesearch(g, s, Hs, max_kl, L, kld, old_params, self.pi)
        #         # print('int:{0:.3f}'.format(self.pi(obsData).log_prob(actsData).detach().mean().item()), end=' ')
        #         # print('new_params:', new_params.mean(), end=' ')
            
        #         disc_causal_entropy = ((-1) * gmsData * self.pi(obsData).log_prob(actsData)).mean()
        #         grad_disc_causal_entropy = get_flat_grads(disc_causal_entropy, self.pi)
        #         # print('grad:{0:.6f}, disc:{1:.6f}'.format(grad_disc_causal_entropy.mean().item(), disc_causal_entropy.item()), end=' ')
        #         new_params += lambda_ * grad_disc_causal_entropy
        #         # print('disc_causal_entropy:', disc_causal_entropy.item())
        #         set_params(self.pi, new_params)
        #         # print('end:{0:.3f}'.format(self.pi(obsData).log_prob(actsData).detach().mean().item()))


        #     correct = [0. for _ in noiseAmpRatioList]
        #     for trAgentData in trAgentLoader:
        #         seqLength = trAgentData['obs'].shape[1] - self.padLen
        #         obsData = torch.Tensor().to(self.device)
        #         for inputIndex in range(self.inputLenTime):
        #             obsData = torch.cat((obsData, trAgentData['obs']\
        #                     [:, self.padLen - self.inputLenTime + inputIndex - self.delayLen + 1:\
        #                     self.padLen - self.inputLenTime + inputIndex - self.delayLen + seqLength + 1, :]), dim=2)
        #         # obsData = torch.cat((obsData, tsData['obs'][:, padLen:, :]), dim=2)
        #         obsDataSq = torch.squeeze(obsData, 0)
        #         actsDataSq = self.act(obsDataSq)
        #         actsData = torch.unsqueeze(actsDataSq, 0)

        #         for noiseAmpIndex, noiseAmpRatio in enumerate(noiseAmpRatioList):
        #             pred, label = getPredsGAIL(trAgentData['obs'][:, self.padLen:,:],\
        #                                     actsData,\
        #                                     trAgentData['label'],\
        #                                     HARTargetNet,\
        #                                     noiseAmpRatio)
        #             correct[noiseAmpIndex] += (pred == label)
        #             # print('[{0}, {1:.3f}]'.format(noiseAmpRatio, correct/nDataTrAg`ent), end=' ')
        #     for trExpData in trExpLoader:
        #         seqLength = trExpData['obs'].shape[1] - self.padLen
        #         obsData = torch.Tensor().to(self.device)
        #         for inputIndex in range(self.inputLenTime):
        #             obsData = torch.cat((obsData, trExpData['obs']\
        #                     [:, self.padLen - self.inputLenTime + inputIndex - self.delayLen + 1:\
        #                     self.padLen - self.inputLenTime + inputIndex - self.delayLen + seqLength + 1, :]), dim=2)
        #         # obsData = torch.cat((obsData, tsData['obs'][:, padLen:, :]), dim=2)
        #         obsDataSq = torch.squeeze(obsData, 0)
        #         actsDataSq = self.act(obsDataSq)
        #         actsData = torch.unsqueeze(actsDataSq, 0)

        #         for noiseAmpIndex, noiseAmpRatio in enumerate(noiseAmpRatioList):
        #             pred, label = getPredsGAIL(trExpData['obs'][:, self.padLen:,:],\
        #                                     actsData,\
        #                                     trExpData['label'],\
        #                                     HARTargetNet,\
        #                                     noiseAmpRatio)
        #             correct[noiseAmpIndex] += (pred == label)



        #     print('[ampRatio, Acc.]:', end=' ')
        #     lineBreakCount = 0
        #     ampSaveCriteria = [0.2, 0.5, 0.1] # three criteria
        #     for noiseAmpIndex, noiseAmpRatio in enumerate(noiseAmpRatioList):
        #         print('[{0}, {1:.1f}]'.\
        #                 format(noiseAmpRatio, 100*correct[noiseAmpIndex]/(nDataTrAgent+nDataTrExp)), end=' ')
        #         accHistory[iIter, noiseAmpIndex] = correct[noiseAmpIndex]/(nDataTrAgent+nDataTrExp)

        #         lineBreakCount += 1
        #         if lineBreakCount == 8 and lineBreakCount != len(noiseAmpRatioList):
        #             print('')
        #             lineBreakCount = 0

        #     with open('./savedModels/varGAIL/logs/' + saveFileName + '_accHistory.npy', 'wb') as f:
        #         np.save(f, accHistory)
        #     with open('./savedModels/varGAIL/logs/' + saveFileName + '_scoreVHistory.npy', 'wb') as f:
        #         np.save(f, scoreVHistory)

        #     compAmpRatio = np.where(np.array(noiseAmpRatioList) == ampSaveCriteria[0])[0][0]
        #     if correct[compAmpRatio]/(nDataTrAgent+nDataTrExp) < bestAcc[0]:
        #         bestAcc[0] = correct[compAmpRatio]/(nDataTrAgent+nDataTrExp)
        #         compAmpRatio2nd = np.where(np.array(noiseAmpRatioList) == ampSaveCriteria[1])[0][0]
        #         bestAcc[1] = correct[compAmpRatio2nd]/(nDataTrAgent+nDataTrExp)
        #         compAmpRatio3rd = np.where(np.array(noiseAmpRatioList) == ampSaveCriteria[2])[0][0]
        #         bestAcc[2] = correct[compAmpRatio3rd]/(nDataTrAgent+nDataTrExp)
                
        #         torch.save(self.pi.state_dict(), './savedModels/varGAIL/' + saveFileName + '_pi.cpkt')
        #         torch.save(self.v.state_dict(), './savedModels/varGAIL/' + saveFileName + '_v.cpkt')
        #         torch.save(self.d.state_dict(), './savedModels/varGAIL/' + saveFileName + '_d.cpkt')
        #         print('model saved!', end=' ')
        #     elif correct[compAmpRatio]/(nDataTrAgent+nDataTrExp) == bestAcc[0]:
        #         compAmpRatio2nd = np.where(np.array(noiseAmpRatioList) == ampSaveCriteria[1])[0][0]
        #         if correct[compAmpRatio2nd]/(nDataTrAgent+nDataTrExp) < bestAcc[1]:
        #             bestAcc[1] = correct[compAmpRatio2nd]/(nDataTrAgent+nDataTrExp)
        #             compAmpRatio3rd = np.where(np.array(noiseAmpRatioList) == ampSaveCriteria[2])[0][0]
        #             bestAcc[2] = correct[compAmpRatio3rd]/(nDataTrAgent+nDataTrExp)

        #             torch.save(self.pi.state_dict(), './savedModels/varGAIL/' + saveFileName + '_pi.cpkt')
        #             torch.save(self.v.state_dict(), './savedModels/varGAIL/' + saveFileName + '_v.cpkt')
        #             torch.save(self.d.state_dict(), './savedModels/varGAIL/' + saveFileName + '_d.cpkt')
        #             print('model saved!', end=' ')
        #         elif correct[compAmpRatio2nd]/(nDataTrAgent+nDataTrExp) == bestAcc[1]:
        #             bestAcc[1] = correct[compAmpRatio2nd]/(nDataTrAgent+nDataTrExp)
        #             compAmpRatio3rd = np.where(np.array(noiseAmpRatioList) == ampSaveCriteria[2])[0][0]
        #             if correct[compAmpRatio3rd]/(nDataTrAgent+nDataTrExp) < bestAcc[2]:
        #                 bestAcc[2] = correct[compAmpRatio3rd]/(nDataTrAgent+nDataTrExp)

        #                 torch.save(self.pi.state_dict(), './savedModels/varGAIL/' + saveFileName + '_pi.cpkt')
        #                 torch.save(self.v.state_dict(), './savedModels/varGAIL/' + saveFileName + '_v.cpkt')
        #                 torch.save(self.d.state_dict(), './savedModels/varGAIL/' + saveFileName + '_d.cpkt')
        #                 print('model saved!', end=' ')
