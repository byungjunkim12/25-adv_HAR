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
        nTX=1,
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
        self.nTX = nTX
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
        expFGM_amp_ratio = self.train_config["expFGM_amp_ratio"]
        evalEvery = self.train_config.get("evalEvery", 1)
        # PSR scaling of the remote attack when evaluating / selecting checkpoints:
        # 'coef' (original) or 'realized' (see getPreds)
        psrMode = self.train_config.get("psrMode", "coef")
        # bounds on the policy log_std (the entropy gradient grows like 1/std**2)
        logStdMin, logStdMax = self.train_config.get("logStdRange", [-10.0, 5.0])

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
                                    attType='whiteFGM',\
                                    nTX=self.nTX, psrMode=psrMode)
            accAmpTrExp = getAcc(trExpLoader,\
                                    HARTargetNet,\
                                    HARTargetNet,\
                                    1,\
                                    1,\
                                    remoteAtt=True,\
                                    inputLen=self.inputLen,\
                                    attAmpRatio=attAmpRatio,\
                                    attType='whiteFGM',\
                                    nTX=self.nTX, psrMode=psrMode)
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
                                    inputLen=self.inputLen,\
                                    nTX=self.nTX, psrMode=psrMode)
            accAmpTrExp = getAcc(trExpLoader,\
                                    HARTargetNet,\
                                    HARTargetNet,\
                                    1,\
                                    1,\
                                    remoteAtt=True,\
                                    attAmpRatio=attAmpRatio,\
                                    attType='random',\
                                    inputLen=self.inputLen,\
                                    nTX=self.nTX, psrMode=psrMode)
            accAmpTr = (accAmpTrAgent * nDataTrAgent + accAmpTrExp * nDataTrExp) /\
                        (nDataTrAgent + nDataTrExp)

            print('[{0}, {1:.1f}]'.format(attAmpRatio, 100*accAmpTr), end=' ')
            lineBreakCount += 1
            if lineBreakCount == 8 and lineBreakCount != len(attAmpRatioList):
                print('')
                lineBreakCount = -1
        if lineBreakCount != 0:
            print('')

        print("GAIL training starts!")
        ampSaveCriteria = [0.2, 0.5, 0.1] # three criteria
        lineBreakCount = 0
        accAmpTrList = [0. for _ in attAmpRatioList]
        for attAmpIndex, attAmpRatio in enumerate(attAmpRatioList):
            accAmpTrAgent = getAcc(trAgentLoader,\
                HARTargetNet,\
                self.act,\
                1,\
                1,\
                remoteAtt=True,\
                attAmpRatio=attAmpRatio,\
                attType='GAIL',\
                inputLen=self.inputLen,\
                nTX=self.nTX, psrMode=psrMode)
            accAmpTrExp = getAcc(trExpLoader,\
                HARTargetNet,\
                self.act,\
                1,\
                1,\
                remoteAtt=True,\
                attAmpRatio=attAmpRatio,\
                attType='GAIL',\
                inputLen=self.inputLen,\
                nTX=self.nTX, psrMode=psrMode)
            accAmpTr = (accAmpTrAgent * nDataTrAgent + accAmpTrExp * nDataTrExp) /\
                        (nDataTrAgent + nDataTrExp)
            accAmpTrList[attAmpIndex] = accAmpTr
            print('[{0}, {1:.1f}]'.format(attAmpRatio, 100*accAmpTr), end=' ')
            lineBreakCount += 1
            if lineBreakCount == 8 and lineBreakCount != len(attAmpRatioList):
                print('')
                lineBreakCount = -1

        bestAcc = [1.001, 1.001, 1.001]
        compAmpRatio = np.where(np.array(attAmpRatioList) == ampSaveCriteria[0])[0][0]
        if accAmpTrList[compAmpRatio]/(nDataTrAgent+nDataTrExp) < bestAcc[0]:
            bestAcc[0] = accAmpTrList[compAmpRatio]/(nDataTrAgent+nDataTrExp)
            compAmpRatio2nd = np.where(np.array(attAmpRatioList) == ampSaveCriteria[1])[0][0]
            bestAcc[1] = accAmpTrList[compAmpRatio2nd]/(nDataTrAgent+nDataTrExp)
            compAmpRatio3rd = np.where(np.array(attAmpRatioList) == ampSaveCriteria[2])[0][0]
            bestAcc[2] = accAmpTrList[compAmpRatio3rd]/(nDataTrAgent+nDataTrExp)

        accHistory = np.zeros((num_iters, len(attAmpRatioList)))
        scoreVHistory = np.zeros((num_iters, 3)) # 0:agentScore, 1:expScore, 2:v
        for iIter in range(num_iters):
            if lineBreakCount != 0:
                print('')
            print('It {}'.format(iIter), end=' ')

            obs = []
            acts = []
            rets = []
            advs = []
            gms = []
            agentScores = []

            correct = [0. for _ in attAmpRatioList]
            for trAgentData in trAgentLoader:
                trAgentObs, _, _ = trAgentData
                seqLength = trAgentObs.shape[1] - self.padLen
                obsData = torch.Tensor().to(self.device)
                for inputIndex in range(self.inputLen):
                    obsData = torch.cat((obsData, trAgentObs\
                        [:, inputIndex : (inputIndex + seqLength), :]), dim=2)
                obsDataSq = torch.squeeze(obsData, 0)
                actsDataSq = self.act(obsDataSq)
                actsData = torch.unsqueeze(actsDataSq, 0)

                obs.append(obsDataSq)
                acts.append(actsDataSq)
                agentScores.append(self.d.get_logits(obsDataSq, actsDataSq))

                gmsData = torch.pow(gae_gamma, torch.arange(seqLength)).to(self.device)
                lmbsData = torch.pow(gae_lambda, torch.arange(seqLength)).to(self.device)
                costsData = (-1) * torch.log(self.d(obsDataSq, actsDataSq)).squeeze().detach()
                discCostsData = gmsData * costsData
                discRetsData = torch.flip(torch.flip(\
                        discCostsData.to(self.device), dims=[0]).cumsum(dim=0), dims=[0])
                retsData = discRetsData / gmsData

                self.v.eval()
                currVals = self.v(obsDataSq).detach()
                nextVals = torch.cat((self.v(obsDataSq)[1:], torch.zeros(1, 1, device=self.device)))
                deltasData = costsData.unsqueeze(-1) + gae_gamma * nextVals - currVals
                advsData = FloatTensor([
                        ((gmsData * lmbsData)[:seqLength - j].unsqueeze(-1) * deltasData[j:]).sum()
                        for j in range(seqLength)]).to(self.device)
                
                gms.append(gmsData)
                rets.append(retsData)
                advs.append(advsData)

            if normalize_advantage:
                advFlatten = torch.Tensor().to(self.device)
                for adv in advs:
                    advFlatten = torch.cat((advFlatten, adv))

                advFlatten = (advFlatten - advFlatten.mean()) / advFlatten.std()
                cumIndex = 0
                
                advsNorm = []
                for adv in advs:
                    advsNorm.append(advFlatten[cumIndex:cumIndex+len(adv)])
                    cumIndex += len(adv)
                advs = advsNorm

            self.d.train()
            expObs = []
            expActs = []
            expScores = []
            for trExpData in trExpLoader:
                trExpObs, _, trExpFGM = trExpData
                seqLength = trExpObs.shape[1] - self.padLen
                expObsDataSq = torch.Tensor().to(self.device)
                for inputIndex in range(self.inputLen):
                    expObsDataSq = torch.cat((expObsDataSq, trExpObs\
                        [:, inputIndex:(inputIndex + seqLength), :]), dim=2)
                expActsDataSq = expFGM_amp_ratio * trExpFGM * \
                    LA.norm(trExpObs[:, self.padLen, :].view(trExpObs.shape[0], -1), dim=1) /\
                    LA.norm(trExpFGM.view(trExpFGM.shape[0], -1), dim=1)
                # print(LA.norm(trExpObs[:, self.padLen, :].view(trExpObs.shape[0], -1), dim=1), end=' ')
                # print(LA.norm(expActsDataSq.view(expActsDataSq.shape[0], -1), dim=1))

                expObs.append(expObsDataSq)
                expActs.append(expActsDataSq)
                expScores.append(self.d.get_logits(expObsDataSq, expActsDataSq))
            
            opt_d.zero_grad()
            lossTotal = torch.tensor(0.0, device=self.device)
            meanScoreAgent = []
            for agentScore in agentScores:
                targetAgent = torch.ones_like(agentScore).to(self.device)
                lossAgent = torch.nn.functional.binary_cross_entropy_with_logits(\
                    agentScore, targetAgent)
                lossTotal = lossTotal + (lossAgent / len(agentScores))
                meanScoreAgent.append(agentScore.mean().item())
            meanScoreExp = []
            for expScore in expScores:
                targetExp = torch.zeros_like(expScore).to(self.device)
                lossExp = torch.nn.functional.binary_cross_entropy_with_logits(\
                    expScore, targetExp)
                lossTotal = lossTotal + (lossExp / len(expScores))
                meanScoreExp.append(expScore.mean().item())
            lossTotal.backward()
            opt_d.step()
            
            print('d_sc: {0:.2f}, {1:.2f}'.format\
                  ((sum(meanScoreAgent) / len(meanScoreAgent)), (sum(meanScoreExp) / len(meanScoreExp))), end=' ')
            scoreVHistory[iIter, 0] = (sum(meanScoreAgent) / len(meanScoreAgent))
            scoreVHistory[iIter, 1] = (sum(meanScoreExp) / len(meanScoreExp))

            del expScores, agentScores

            self.v.train()
            vList = []
            for obsData, retsData, actsData, advsData, gmsData in zip(obs, rets, acts, advs, gms):
                old_params = get_flat_params(self.v).detach()
                old_v = self.v(obsData).detach()

                def constraint():
                    return ((old_v - self.v(obsData)) ** 2).mean()

                grad_diff = get_flat_grads(constraint(), self.v)

                def Hv(v):
                    hessian = get_flat_grads(torch.dot(grad_diff, v), self.v).detach()
                    return hessian

                g = get_flat_grads(
                    ((-1) * (self.v(obsData).squeeze() - retsData) ** 2).mean(), self.v).detach()
                vList.append(((-1) * (self.v(obsData).squeeze() - retsData) ** 2).mean().item())

                s = conjugate_gradient(Hv, g).detach()

                Hs = Hv(s).detach()
                alpha = torch.sqrt(2 * eps / torch.dot(s, Hs))
                # print('alpha:', alpha, 's:', s[:10])
                new_params = old_params + alpha * s

                # print('v:', ((-1) * (self.v(obsData).squeeze() - retsData) ** 2).mean())
                set_params(self.v, new_params)
            
                # print('v: {0:.1f}'.format(sum(vList)/len(vList)), end=' ')
                scoreVHistory[iIter, 2] = sum(vList)/len(vList)

                self.pi.train()
                old_params = get_flat_params(self.pi).detach()
                try:
                    old_distb = self.pi(obsData)
                except ValueError:
                    ls = self.pi.log_std.detach()
                    print('invalid policy, log_std min/max/nan:', ls.min().item(),\
                          ls.max().item(), torch.isnan(ls).sum().item())
                    raise
                # print(old_distb.mean.detach(), old_distb.covariance_matrix.sum(-1).detach(), end=' ')
                # print('old:{0:.3f}'.format(old_distb.log_prob(actsData).detach().mean().item()), end=' ')

                def L():
                    distb = self.pi(obsData)
                    # print('distb: {0:.3f}, {1:.3f}'.format(torch.mean(distb.mean).item(), torch.mean(distb.covariance_matrix).item()), end=' ')
                    # print('distb:', distb.mean, distb.covariance_matrix.sum(-1), end=' ')
                    return (advsData * torch.exp(distb.log_prob(actsData)
                                - old_distb.log_prob(actsData).detach())).mean()

                def kld():
                    distb = self.pi(obsData)
                    old_mean = old_distb.mean.detach()
                    old_cov = old_distb.covariance_matrix.sum(-1).detach()
                    mean = distb.mean
                    cov = distb.covariance_matrix.sum(-1)
                    return (0.5) * ((old_cov / cov).sum(-1)
                            + (((old_mean - mean) ** 2) / cov).sum(-1)
                            - self.action_dim
                            + torch.log(cov).sum(-1)
                            - torch.log(old_cov).sum(-1)).mean()

                grad_kld_old_param = get_flat_grads(kld(), self.pi)

                def Hv(v):
                    hessian = get_flat_grads(torch.dot(grad_kld_old_param, v), self.pi).detach()
                    return hessian + cg_damping * v

                g = get_flat_grads(L(), self.pi).detach()
                # if torch.isnan(g).sum() > 0:
                #     print('nanCount g:', torch.isnan(g).sum().item(), 'L:', torch.isnan(L()).sum().item())
                # print('before {0:.2f}'.format(L().detach().item()), end=' ')
                s = conjugate_gradient(Hv, g).detach()
                Hs = Hv(s).detach()
                new_params = rescale_and_linesearch(g, s, Hs, max_kl, L, kld, old_params, self.pi)
                # print('int:{0:.3f}'.format(self.pi(obsData).log_prob(actsData).detach().mean().item()), end=' ')
                # print('new_params:', new_params.mean(), end=' ')
            
                disc_causal_entropy = ((-1) * gmsData * self.pi(obsData).log_prob(actsData)).mean()
                grad_disc_causal_entropy = get_flat_grads(disc_causal_entropy, self.pi)
                # print('grad:{0:.6f}, disc:{1:.6f}'.format(grad_disc_causal_entropy.mean().item(), disc_causal_entropy.item()), end=' ')
                new_params += lambda_ * grad_disc_causal_entropy
                # print('disc_causal_entropy:', disc_causal_entropy.item())
                set_params(self.pi, new_params)
                # the entropy term is not KL-constrained; as std shrinks its gradient
                # (~1/std**2) explodes the policy weights: keep log_std in range and
                # revert anything else invalid
                with torch.no_grad():
                    self.pi.log_std.clamp_(logStdMin, logStdMax)
                try:
                    self.pi(obsData)
                except ValueError:
                    print('Invalid policy update, skipped!', end=' ')
                    set_params(self.pi, old_params)
                # print('end:{0:.3f}'.format(self.pi(obsData).log_prob(actsData).detach().mean().item()))


            # evaluating the policy (8 amplitudes x all training data) takes ~95% of an
            # iteration (TAR: ~5.5 s vs. <0.5 s for the update), so
            # optionally do it (and checkpoint selection) every evalEvery iterations
            if (iIter + 1) % evalEvery != 0 and iIter != num_iters - 1:
                continue

            lineBreakCount = 0
            accAmpTrList = [0 for _ in attAmpRatioList]
            for attAmpIndex, attAmpRatio in enumerate(attAmpRatioList):
                accAmpTrAgent = getAcc(trAgentLoader,\
                    HARTargetNet,\
                    self.act,\
                    1,\
                    1,\
                    remoteAtt=True,\
                    attAmpRatio=attAmpRatio,\
                    attType='GAIL',\
                    inputLen=self.inputLen,\
                    nTX=self.nTX, psrMode=psrMode)
                accAmpTrExp = getAcc(trExpLoader,\
                    HARTargetNet,\
                    self.act,\
                    1,\
                    1,\
                    remoteAtt=True,\
                    attAmpRatio=attAmpRatio,\
                    attType='GAIL',\
                    inputLen=self.inputLen,\
                    nTX=self.nTX, psrMode=psrMode)
                accAmpTr = (accAmpTrAgent * nDataTrAgent + accAmpTrExp * nDataTrExp) /\
                            (nDataTrAgent + nDataTrExp)
                accAmpTrList[attAmpIndex] = accAmpTr
                print('[{0}, {1:.1f}]'.format(attAmpRatio, 100*accAmpTr), end=' ')
                lineBreakCount += 1
                if lineBreakCount == 8 and lineBreakCount != len(attAmpRatioList):
                    print('')
                    lineBreakCount = -1
            # if lineBreakCount != 0:
            #     print('')

            logDir = './model/GAIL/logs/'
            with open(logDir + saveFileName + '_accHistory.npy', 'wb') as f:
                np.save(f, accHistory)
            with open(logDir + saveFileName + '_scoreVHistory.npy', 'wb') as f:
                np.save(f, scoreVHistory)

            saveModelDir = './model/GAIL/'
            compAmpRatio = np.where(np.array(attAmpRatioList) == ampSaveCriteria[0])[0][0]
            if accAmpTrList[compAmpRatio]/(nDataTrAgent+nDataTrExp) < bestAcc[0]:
                bestAcc[0] = accAmpTrList[compAmpRatio]/(nDataTrAgent+nDataTrExp)
                compAmpRatio2nd = np.where(np.array(attAmpRatioList) == ampSaveCriteria[1])[0][0]
                bestAcc[1] = accAmpTrList[compAmpRatio2nd]/(nDataTrAgent+nDataTrExp)
                compAmpRatio3rd = np.where(np.array(attAmpRatioList) == ampSaveCriteria[2])[0][0]
                bestAcc[2] = accAmpTrList[compAmpRatio3rd]/(nDataTrAgent+nDataTrExp)
                
                torch.save(self.pi.state_dict(), saveModelDir + saveFileName + '_pi.cpkt')
                torch.save(self.v.state_dict(), saveModelDir + saveFileName + '_v.cpkt')
                torch.save(self.d.state_dict(), saveModelDir + saveFileName + '_d.cpkt')
                print('model saved!', end=' ')
            elif accAmpTrList[compAmpRatio]/(nDataTrAgent+nDataTrExp) == bestAcc[0]:
                compAmpRatio2nd = np.where(np.array(attAmpRatioList) == ampSaveCriteria[1])[0][0]
                if accAmpTrList[compAmpRatio2nd]/(nDataTrAgent+nDataTrExp) < bestAcc[1]:
                    bestAcc[1] = accAmpTrList[compAmpRatio2nd]/(nDataTrAgent+nDataTrExp)
                    compAmpRatio3rd = np.where(np.array(attAmpRatioList) == ampSaveCriteria[2])[0][0]
                    bestAcc[2] = accAmpTrList[compAmpRatio3rd]/(nDataTrAgent+nDataTrExp)

                    torch.save(self.pi.state_dict(), saveModelDir + saveFileName + '_pi.cpkt')
                    torch.save(self.v.state_dict(), saveModelDir + saveFileName + '_v.cpkt')
                    torch.save(self.d.state_dict(), saveModelDir + saveFileName + '_d.cpkt')
                    print('model saved!', end=' ')
                elif accAmpTrList[compAmpRatio2nd]/(nDataTrAgent+nDataTrExp) == bestAcc[1]:
                    bestAcc[1] = accAmpTrList[compAmpRatio2nd]/(nDataTrAgent+nDataTrExp)
                    compAmpRatio3rd = np.where(np.array(attAmpRatioList) == ampSaveCriteria[2])[0][0]
                    if accAmpTrList[compAmpRatio3rd]/(nDataTrAgent+nDataTrExp) < bestAcc[2]:
                        bestAcc[2] = accAmpTrList[compAmpRatio3rd]/(nDataTrAgent+nDataTrExp)

                        torch.save(self.pi.state_dict(), saveModelDir + saveFileName + '_pi.cpkt')
                        torch.save(self.v.state_dict(), saveModelDir + saveFileName + '_v.cpkt')
                        torch.save(self.d.state_dict(), saveModelDir + saveFileName + '_d.cpkt')
                        print('model saved!', end=' ')
